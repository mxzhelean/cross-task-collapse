"""
Rate-limited Gemini 3.5 Flash-Lite inference client with crash-resilient caching (Step 8).

Executes all rendered prompt files under data/prompts/ (6 regimes x 2 tasks = 12 files,
100 trials each = 1,200 prompts) with:
  - Deterministic greedy decoding (temperature=0.0, stop_sequences=["\\n"]).
  - Thread-safe global RPM rate limiter (defaults to 14 RPM to stay safely under
    Gemini Free Tier 15 RPM quota; override via --rpm for paid Tier 1).
  - Non-retryable 400 fail-fast + smart retryDelay backoff on transient 429/503 errors.
  - Crash-resilient per-request caching via InferenceResponseCache.

Writes structured response files to data/raw_responses/responses_<regime_id>_<task_id>.jsonl.

Usage:
  # 1. Free Tier (15 RPM limit) - 5-trial smoke test (~4 min for 60 calls):
  python -m src.inference.api_client --limit 5 --rpm 14 --workers 2

  # 2. Free Tier (15 RPM limit) - full 1,200-prompt run (~85 min, crash-resumable):
  python -m src.inference.api_client --rpm 14 --workers 2

  # 3. Paid Tier 1 (if billing enabled in AI Studio) - full run in ~2 min:
  python -m src.inference.api_client --rpm 300 --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from google import genai
from google.genai import types

from src.runner.cache import InferenceResponseCache, compute_request_key
from src.utils.logger import init_logger


def _load_dotenv_if_present(env_path: str | Path = ".env") -> None:
    """Lightweight .env loader so GEMINI_API_KEY is picked up if not exported in shell."""
    p = Path(env_path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class ThreadSafeRateLimiter:
    """Enforces a strict minimum time interval across threads to respect RPM quotas."""

    def __init__(self, rpm: float) -> None:
        self.rpm = float(rpm)
        self.min_interval = 60.0 / self.rpm if self.rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed_time = 0.0

    def acquire(self) -> None:
        if self.min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait_sec = self._next_allowed_time - now
            if wait_sec > 0:
                self._next_allowed_time += self.min_interval
            else:
                self._next_allowed_time = now + self.min_interval
                wait_sec = 0.0
        if wait_sec > 0:
            time.sleep(wait_sec)


def _extract_retry_delay_seconds(err_msg: str) -> Optional[float]:
    """Parse Google API 'Please retry in X.XXs' hint if present."""
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", err_msg, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _extract_logprobs_payload(candidate: Any) -> Tuple[List[Dict[str, Any]], bool]:
    """Serialize Gemini SDK candidate.logprobs_result into JSON-serializable dicts."""
    lp_res = getattr(candidate, "logprobs_result", None)
    if lp_res is None:
        return [], False

    chosen_list = getattr(lp_res, "chosen_candidates", None) or []
    top_list = getattr(lp_res, "top_candidates", None) or []
    if not chosen_list:
        return [], False

    steps: List[Dict[str, Any]] = []
    for step_idx, chosen in enumerate(chosen_list):
        top_cands_serialized: List[Dict[str, Any]] = []
        if step_idx < len(top_list):
            step_top = getattr(top_list[step_idx], "candidates", None) or []
            for tc in step_top:
                top_cands_serialized.append(
                    {
                        "token": getattr(tc, "token", ""),
                        "token_id": getattr(tc, "token_id", None),
                        "logprob": float(getattr(tc, "log_probability", float("nan"))),
                    }
                )

        steps.append(
            {
                "step": step_idx,
                "chosen_token": getattr(chosen, "token", ""),
                "chosen_token_id": getattr(chosen, "token_id", None),
                "chosen_logprob": float(getattr(chosen, "log_probability", float("nan"))),
                "top_candidates": top_cands_serialized,
            }
        )

    return steps, True


class GeminiAttractorInferenceClient:
    """Thread-safe Gemini API client with RPM pacing, smart retry, and disk cache."""

    def __init__(
        self,
        model_name: str,
        cache: InferenceResponseCache,
        logger: Any,
        rate_limiter: ThreadSafeRateLimiter,
        temperature: float = 0.0,
        max_output_tokens: int = 32,
        use_logprobs: bool = False,
        logprobs_k: int = 5,
        stop_sequences: Optional[List[str]] = None,
        max_retries: int = 6,
        base_backoff: float = 3.0,
    ) -> None:
        _load_dotenv_if_present()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in environment or .env file."
            )

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.cache = cache
        self.logger = logger
        self.rate_limiter = rate_limiter
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.use_logprobs = bool(use_logprobs)
        self.logprobs_k = int(logprobs_k) if self.use_logprobs else 0
        self.stop_sequences = list(stop_sequences) if stop_sequences is not None else ["\n"]
        self.max_retries = int(max_retries)
        self.base_backoff = float(base_backoff)

    def _inc_counter(self, key: str, delta: int = 1) -> None:
        if hasattr(self.logger, "counters") and key in self.logger.counters:
            self.logger.counters[key] += delta

    def infer_single(self, prompt_record: Dict[str, Any]) -> Dict[str, Any]:
        """Run or retrieve cached inference for a single prompt record."""
        prompt_text = prompt_record["prompt_text"]
        req_key = compute_request_key(
            model_name=self.model_name,
            prompt_text=prompt_text,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            response_logprobs=self.use_logprobs,
            logprobs_k=self.logprobs_k,
            stop_sequences=self.stop_sequences,
        )

        self._inc_counter("api_calls_total", 1)
        cached = self.cache.get(req_key)
        if cached is not None:
            self._inc_counter("cache_hits", 1)
            if self.use_logprobs and not cached.get("logprobs_present", False):
                self._inc_counter("logprobs_missing", 1)
            return {
                **prompt_record,
                "model_name": self.model_name,
                "request_key": req_key,
                "from_cache": True,
                "inference": cached,
            }

        config_kwargs: Dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "stop_sequences": self.stop_sequences,
        }
        if self.use_logprobs:
            config_kwargs["response_logprobs"] = True
            config_kwargs["logprobs"] = self.logprobs_k

        gen_config = types.GenerateContentConfig(**config_kwargs)

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                self.rate_limiter.acquire()
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt_text,
                    config=gen_config,
                )
                self._inc_counter("api_calls_live", 1)

                candidates = getattr(response, "candidates", None) or []
                if not candidates:
                    raise RuntimeError(f"Empty candidates returned for {prompt_record['prompt_id']}")

                cand = candidates[0]
                raw_text = getattr(response, "text", None)
                if raw_text is None:
                    parts = getattr(getattr(cand, "content", None), "parts", None) or []
                    raw_text = "".join(getattr(p, "text", "") or "" for p in parts)

                finish_reason = str(getattr(cand, "finish_reason", "UNKNOWN"))
                if self.use_logprobs:
                    token_steps, lp_ok = _extract_logprobs_payload(cand)
                    if not lp_ok:
                        self._inc_counter("logprobs_missing", 1)
                else:
                    token_steps, lp_ok = [], False

                usage = getattr(response, "usage_metadata", None)
                usage_dict = {
                    "prompt_tokens": getattr(usage, "prompt_token_count", None),
                    "output_tokens": getattr(usage, "candidates_token_count", None),
                    "total_tokens": getattr(usage, "total_token_count", None),
                }

                payload = {
                    "raw_text": raw_text,
                    "finish_reason": finish_reason,
                    "logprobs_present": lp_ok,
                    "token_steps": token_steps,
                    "usage": usage_dict,
                }

                self.cache.put(
                    request_key=req_key,
                    response_payload=payload,
                    metadata={
                        "prompt_id": prompt_record["prompt_id"],
                        "regime_id": prompt_record["regime_id"],
                        "task_id": prompt_record["task_id"],
                    },
                )

                return {
                    **prompt_record,
                    "model_name": self.model_name,
                    "request_key": req_key,
                    "from_cache": False,
                    "inference": payload,
                }

            except Exception as exc:
                last_exc = exc
                err_str = str(exc)

                # Fail fast on non-retryable 400 Invalid Argument errors
                if "400" in err_str and "INVALID_ARGUMENT" in err_str:
                    self._inc_counter("api_errors", 1)
                    self.logger.error(
                        stage="api_client",
                        event="non_retryable_400",
                        message=f"Non-retryable 400 error on {prompt_record['prompt_id']}: {err_str}",
                    )
                    raise RuntimeError(f"Non-retryable 400 error on {prompt_record['prompt_id']}") from exc

                self._inc_counter("api_retries", 1)
                if attempt < self.max_retries - 1:
                    hinted_delay = _extract_retry_delay_seconds(err_str)
                    exp_delay = self.base_backoff * (2 ** attempt)
                    sleep_s = max(hinted_delay or 0.0, exp_delay) + random.uniform(0.5, 1.5)
                    self.logger.warning(
                        stage="api_client",
                        event="transient_api_retry",
                        message=(
                            f"Transient error on {prompt_record['prompt_id']} "
                            f"(attempt {attempt + 1}/{self.max_retries}, backing off {sleep_s:.1f}s): {err_str[:220]}"
                        ),
                    )
                    time.sleep(sleep_s)

        self._inc_counter("api_errors", 1)
        self.logger.error(
            stage="api_client",
            event="api_call_failed",
            message=f"Exhausted retries for {prompt_record['prompt_id']}: {last_exc}",
        )
        raise RuntimeError(f"Failed inference on {prompt_record['prompt_id']}") from last_exc


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_inference_pipeline(
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    regimes_cfg_path: str | Path = "configs/regimes.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
    regime_filter: Optional[List[str]] = None,
    task_filter: Optional[List[str]] = None,
    limit_per_file: Optional[int] = None,
    workers_override: Optional[int] = None,
    rpm_override: Optional[float] = None,
    use_logprobs_override: Optional[bool] = None,
) -> Dict[str, Any]:
    with Path(exp_cfg_path).open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)
    with Path(regimes_cfg_path).open("r", encoding="utf-8") as f:
        reg_cfg = yaml.safe_load(f)

    runtime_cfg: Dict[str, Any] = {}
    if Path(runtime_cfg_path).is_file():
        with Path(runtime_cfg_path).open("r", encoding="utf-8") as f:
            runtime_cfg = yaml.safe_load(f) or {}

    exp_id = exp_cfg["experiment_meta"]["exp_id"]
    logger = init_logger(
        exp_id=f"{exp_id}_inference",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[exp_cfg_path, regimes_cfg_path, runtime_cfg_path],
    )

    model_cfg = exp_cfg.get("model", runtime_cfg.get("model", {}))
    inf_cfg = exp_cfg.get("inference", runtime_cfg.get("inference", {}))
    cache_cfg = runtime_cfg.get("cache", {})

    model_name = str(model_cfg.get("name", model_cfg.get("model_name", "gemini-3.5-flash-lite")))
    temperature = float(inf_cfg.get("temperature", 0.0))
    max_output_tokens = int(inf_cfg.get("max_output_tokens", 32))
    use_logprobs = (
        bool(use_logprobs_override)
        if use_logprobs_override is not None
        else bool(inf_cfg.get("use_logprobs", False))
    )
    logprobs_k = int(inf_cfg.get("top_logprobs", inf_cfg.get("logprobs_k", 5)))
    rpm = float(rpm_override if rpm_override is not None else inf_cfg.get("rpm", 14.0))
    max_workers = int(workers_override or inf_cfg.get("max_workers", 2 if rpm <= 20 else 12))
    chunk_size = int(inf_cfg.get("batch_size", 25 if rpm <= 20 else 50))

    cache_file = cache_cfg.get(
        "inference_cache_file", "cache/inference_responses_gemini35.jsonl"
    )
    cache = InferenceResponseCache(cache_file=cache_file)
    rate_limiter = ThreadSafeRateLimiter(rpm=rpm)

    client = GeminiAttractorInferenceClient(
        model_name=model_name,
        cache=cache,
        logger=logger,
        rate_limiter=rate_limiter,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        use_logprobs=use_logprobs,
        logprobs_k=logprobs_k,
        stop_sequences=["\n"],
    )

    prompts_dir = Path(reg_cfg.get("output_dir", "data/prompts"))
    responses_dir = Path(inf_cfg.get("output_dir", "data/raw_responses"))

    regimes = [
        r for r in reg_cfg["regimes"].keys()
        if not regime_filter or r in regime_filter
    ]
    tasks = [
        t for t in reg_cfg["tasks"].keys()
        if not task_filter or t in task_filter
    ]

    logger.info(
        stage="api_client",
        event="inference_config_loaded",
        message=(
            f"Model={model_name} | rpm={rpm} | workers={max_workers} | "
            f"use_logprobs={use_logprobs} | existing_cache={cache.stats()['cached_entries']}"
        ),
    )

    artifacts: List[Path] = []
    total_conditions = len(regimes) * len(tasks)
    cond_idx = 0

    for regime_id in regimes:
        for task_id in tasks:
            cond_idx += 1
            in_path = prompts_dir / f"prompts_{regime_id}_{task_id}.jsonl"
            if not in_path.is_file():
                logger.error(
                    stage="api_client",
                    event="missing_prompt_file",
                    message=f"Prompt file not found: {in_path}",
                )
                logger.finalize(status="failed")
                raise FileNotFoundError(f"Missing prompt file: {in_path}")

            records = _read_jsonl(in_path)
            if limit_per_file is not None:
                records = records[:limit_per_file]

            ordered_results: List[Optional[Dict[str, Any]]] = [None] * len(records)
            t0 = time.perf_counter()

            for start_idx in range(0, len(records), chunk_size):
                batch_indices = list(range(start_idx, min(start_idx + chunk_size, len(records))))

                for batch_attempt in range(3):
                    pool = ThreadPoolExecutor(max_workers=max_workers)
                    future_map = {
                        pool.submit(client.infer_single, records[i]): i
                        for i in batch_indices
                    }
                    try:
                        for fut in as_completed(future_map, timeout=600):
                            idx = future_map[fut]
                            ordered_results[idx] = fut.result()
                        pool.shutdown(wait=True)
                        break
                    except TimeoutError as exc:
                        pool.shutdown(wait=False, cancel_futures=True)
                        if batch_attempt < 2:
                            logger.warning(
                                stage="api_client",
                                event="batch_timeout_retry",
                                message=(
                                    f"[{regime_id} | {task_id}] Batch at {start_idx} timed out; "
                                    f"retrying ({batch_attempt + 1}/2)..."
                                ),
                            )
                            time.sleep(10)
                        else:
                            logger.error(
                                stage="api_client",
                                event="batch_timeout",
                                message=f"[{regime_id} | {task_id}] Batch at {start_idx} timed out after retries.",
                            )
                            logger.finalize(status="failed")
                            raise RuntimeError("Inference batch timed out after retries.") from exc

            elapsed = time.perf_counter() - t0
            final_results = [r for r in ordered_results if r is not None]
            assert len(final_results) == len(records)

            out_path = responses_dir / f"responses_{regime_id}_{task_id}.jsonl"
            _write_jsonl(out_path, final_results)
            artifacts.append(out_path)

            sample_out = final_results[0]["inference"]["raw_text"] if final_results else ""
            logger.info(
                stage="api_client",
                event="condition_completed",
                message=(
                    f"[{cond_idx}/{total_conditions}] {regime_id} | {task_id}: "
                    f"{len(final_results)} done in {elapsed:.1f}s | sample='{sample_out}'"
                ),
                data={
                    "regime_id": regime_id,
                    "task_id": task_id,
                    "count": len(final_results),
                    "elapsed_sec": round(elapsed, 2),
                    "cache_stats": cache.stats(),
                },
            )

    logger.register_artifacts(artifacts)
    return logger.finalize(status="completed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gemini 3.5 Flash-Lite attractor inference.")
    parser.add_argument("--regimes", nargs="*", default=None, help="Optional subset of regime IDs.")
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task IDs.")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N trials per file.")
    parser.add_argument("--workers", type=int, default=None, help="Override thread pool max_workers.")
    parser.add_argument("--rpm", type=float, default=None, help="Max requests per minute (default 14 for Free Tier).")
    parser.add_argument("--use-logprobs", action="store_true", help="Enable response_logprobs (only if supported).")
    args = parser.parse_args()

    run_inference_pipeline(
        regime_filter=args.regimes,
        task_filter=args.tasks,
        limit_per_file=args.limit,
        workers_override=args.workers,
        rpm_override=args.rpm,
        use_logprobs_override=True if args.use_logprobs else None,
    )


if __name__ == "__main__":
    main()