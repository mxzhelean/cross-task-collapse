"""
Token-level vocabulary generator and boundary auditor for Gemini models.

Generates and validates:
  1. data/vocab/nonce_1tok.json       (Pure 1-token nonce words for Regime A)
  2. data/vocab/nonce_2tok.json       (Pure 2-token nonce words for Regime A)
  3. data/vocab/entities_aligned.json (2-token & 3-token real entities across 12 domains for Regime B/C)

Usage:
  python -m src.generator.token_auditor
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from dotenv import load_dotenv

try:
    from google import genai
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing 'google-genai' package. Install it via: pip install google-genai"
    ) from exc

from src.utils.logger import ExperimentLogger, init_logger


# ==============================================================================
# Load curated 12-Domain Academic Entity Seed Pool (for Regime B & Regime C)
# ==============================================================================
def load_seed_domain_entities(seed_path: str | Path) -> Dict[str, List[str]]:
    """Load curated domain entity candidates from external JSON file."""
    path = Path(seed_path)
    if not path.is_file():
        raise FileNotFoundError(f"Seed domain entities file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(domain): [str(e) for e in items] for domain, items in data.items()}


# ==============================================================================
# English Word Filter & Syllable-Based Nonce Generator
# ==============================================================================
def _load_english_lexicon() -> Set[str]:
    lexicon: Set[str] = set()
    try:
        from wordfreq import top_n_list
        lexicon.update(w.lower() for w in top_n_list("en", 100000))
    except ImportError:
        pass

    try:
        from nltk.corpus import words as nltk_words
        lexicon.update(w.lower() for w in nltk_words.words())
    except Exception:
        pass

    sys_dict = Path("/usr/share/dict/words")
    if sys_dict.is_file():
        with sys_dict.open("r", encoding="utf-8", errors="ignore") as f:
            lexicon.update(line.strip().lower() for line in f if line.strip())

    builtin_blocklist = {
        "pork", "blip", "vox", "zurg", "bard", "bolt", "brim", "cart", "clam",
        "clip", "clog", "crab", "cram", "crib", "crop", "crow", "curb", "curl",
        "dart", "deck", "dent", "disk", "dock", "dorm", "drip", "drop", "drum",
        "dusk", "dust", "fang", "farm", "fawn", "fern", "film", "firm", "flag",
        "flap", "flat", "flaw", "fled", "flip", "flop", "flow", "flux", "foam",
        "foil", "fold", "folk", "fond", "font", "ford", "fork", "form", "fort",
        "foul", "fowl", "frog", "frost", "fund", "gale", "gall", "gasp", "gear",
        "germ", "gift", "gild", "gill", "glad", "glen", "glib", "glob", "glow",
        "glue", "glum", "gnat", "goal", "goat", "gold", "golf", "gong", "good",
        "gore", "gown", "grab", "gram", "gray", "grid", "grim", "grin", "grip",
        "grit", "grow", "grub", "gulf", "gull", "gulp", "gust", "hack", "hail",
        "hale", "half", "hall", "halt", "hand", "hang", "hard", "hare", "harm",
        "harp", "hash", "haste", "hawk", "haze", "helm", "help", "herb", "herd",
        "hint", "hive", "hold", "hole", "home", "hood", "hook", "hope", "horn",
        "host", "howl", "hull", "hump", "hung", "hunt", "hurl", "husk", "hymn",
    }
    lexicon.update(builtin_blocklist)
    return lexicon


def generate_nonce_candidates(seed: int = 42, limit: int = 15000) -> List[str]:
    rng = random.Random(seed)
    onsets_single = list("bdfgklmnprstvwz")
    onsets_cluster = [
        "bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr",
        "kl", "kr", "pl", "pr", "sk", "sl", "sm", "sn", "sp",
        "st", "sw", "tr", "tw", "vr", "zv",
    ]
    vowels = ["a", "e", "i", "o", "u"]
    codas_single = list("bdfgklmnprstvz") + [
        "ff", "ll", "ss", "zz", "ck", "ng", "nk", "nt", "mp",
        "nd", "rk", "rm", "rn", "rp", "rt", "sk", "sp", "st",
    ]

    lexicon = _load_english_lexicon()
    all_onsets = onsets_single + onsets_cluster
    raw_pool: List[str] = []

    # Pattern 1: CVC / CCVC / CVCC (4-5 chars)
    for o in all_onsets:
        for v in vowels:
            for c in codas_single:
                word = f"{o}{v}{c}"
                if 4 <= len(word) <= 5 and word not in lexicon:
                    if not any(word[i] == word[i + 1] == word[i + 2] for i in range(len(word) - 2)):
                        raw_pool.append(word)

    # Pattern 2: CVCV (4 chars, high 1-token hit rate in SentencePiece)
    for c1 in onsets_single:
        for v1 in vowels:
            for c2 in onsets_single:
                for v2 in vowels:
                    word = f"{c1}{v1}{c2}{v2}"
                    if word not in lexicon:
                        raw_pool.append(word)

    rng.shuffle(raw_pool)
    seen: Set[str] = set()
    candidates: List[str] = []
    for w in raw_pool:
        if w not in seen:
            seen.add(w)
            candidates.append(w)
            if len(candidates) >= limit:
                break
    return candidates


# ==============================================================================
# Persistent Disk Cache + Gemini count_tokens Client
# ==============================================================================
class GeminiTokenCounter:
    """Thread-safe Gemini count_tokens wrapper with local JSON disk cache and retry visibility."""

    def __init__(
        self,
        model_id: str,
        api_key: str,
        cache_path: str | Path,
        max_retries: int = 4,
        backoff_base_sec: float = 2.0,
        batch_sleep_sec: float = 0.05,
        logger: Optional[ExperimentLogger] = None,
    ) -> None:
        self.model_id = model_id
        self.client = genai.Client(api_key=api_key)
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.backoff_base_sec = backoff_base_sec
        self.batch_sleep_sec = batch_sleep_sec
        self.logger = logger

        self._lock = threading.Lock()
        self._dirty_writes = 0
        self.live_calls = 0
        self.cache_hits = 0
        self._warned_retry = False
        self._cache: Dict[str, int] = self._load_cache()

    def _load_cache(self) -> Dict[str, int]:
        if self.cache_path.is_file():
            try:
                with self.cache_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return {str(k): int(v) for k, v in data.items()}
            except Exception:
                return {}
        return {}

    def _write_cache_unlocked(self) -> None:
        tmp_path = self.cache_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(self._cache, f, indent=2, ensure_ascii=False, sort_keys=True)
        tmp_path.replace(self.cache_path)
        self._dirty_writes = 0

    def flush_cache(self) -> None:
        with self._lock:
            self._write_cache_unlocked()

    def count(self, text: str) -> int:
        cache_key = f"{self.model_id}::{text}"
        with self._lock:
            if cache_key in self._cache:
                self.cache_hits += 1
                return self._cache[cache_key]

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.models.count_tokens(
                    model=self.model_id,
                    contents=text,
                )
                tok_count = int(resp.total_tokens)
                with self._lock:
                    self.live_calls += 1
                    self._cache[cache_key] = tok_count
                    self._dirty_writes += 1
                    if self._dirty_writes >= 50:
                        self._write_cache_unlocked()
                if self.batch_sleep_sec > 0:
                    time.sleep(self.batch_sleep_sec)
                return tok_count
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    sleep_s = self.backoff_base_sec * (2 ** attempt)
                    if self.logger and not self._warned_retry:
                        self._warned_retry = True
                        self.logger.warning(
                            stage="token_auditor",
                            event="count_tokens_retry",
                            message=f"Rate limit or transient error on count_tokens (backing off {sleep_s:.1f}s): {exc}",
                        )
                    time.sleep(sleep_s)

        if self.logger:
            self.logger.error(
                stage="token_auditor",
                event="count_tokens_failed",
                message=f"Failed count_tokens for text={text!r} after retries: {last_err}",
            )
        raise RuntimeError(f"count_tokens failed for {text!r}: {last_err}")


# ==============================================================================
# Boundary & Length Auditor
# ==============================================================================
class TokenBoundaryAuditor:
    """Audits token length at generation slots (>Item) and prevents cross-delimiter BPE merges."""

    def __init__(
        self,
        counter: GeminiTokenCounter,
        check_leading_space: bool = True,
        check_symbol_isolation: bool = True,
        check_nl_punctuation: bool = True,
    ) -> None:
        self.counter = counter
        self.check_leading_space = check_leading_space
        self.check_symbol_isolation = check_symbol_isolation
        self.check_nl_punctuation = check_nl_punctuation

        # Standalone prefix baselines (never let two delimiters touch each other)
        self.tok_gt = self.counter.count(">")
        self.tok_comma_sp = self.counter.count(", ")
        self.tok_lbrack = self.counter.count("[")
        self.tok_space = self.counter.count(" ")

    def audit_symbol_item(self, item: str) -> Tuple[bool, int, str]:
        """
        Validate an item in symbolic graph slots (`>Item`, `, Item>`, `[Item>`).
        Buckets by `len_after_gt` (exact token count at generation site `=> A>Item`).
        """
        c_gt_item = self.counter.count(f">{item}")
        len_after_gt = c_gt_item - self.tok_gt
        if len_after_gt <= 0:
            return False, len_after_gt, f"invalid_len ({len_after_gt})"

        if self.check_symbol_isolation:
            # Appending a single delimiter ('>', ',', ']') must add exactly +1 token
            if self.counter.count(f">{item}>") - c_gt_item != 1:
                return False, len_after_gt, "right_gt_bpe_merge"
            if self.counter.count(f">{item},") - c_gt_item != 1:
                return False, len_after_gt, "right_comma_bpe_merge"
            if self.counter.count(f">{item}]") - c_gt_item != 1:
                return False, len_after_gt, "right_rbrack_bpe_merge"

            # Check `, Item>` right-side isolation
            c_comma_item = self.counter.count(f", {item}")
            if self.counter.count(f", {item}>") - c_comma_item != 1:
                return False, len_after_gt, "comma_gt_bpe_merge"

        if self.check_leading_space:
            # Check bracket-initial `[Item>` right-side isolation
            c_lbrack_item = self.counter.count(f"[{item}")
            if self.counter.count(f"[{item}>") - c_lbrack_item != 1:
                return False, len_after_gt, "lbrack_gt_bpe_merge"

        return True, len_after_gt, "ok"

    def audit_real_entity(self, entity: str) -> Tuple[bool, int, str]:
        """Validate a real entity across both symbolic graph slots and NL punctuation."""
        sym_ok, len_after_gt, reason = self.audit_symbol_item(entity)
        if not sym_ok:
            return False, len_after_gt, reason

        if self.check_nl_punctuation:
            c_sp_ent = self.counter.count(f" {entity}")
            len_nl = c_sp_ent - self.tok_space
            # Capitalized entities lose leading '▁' after '>', shifting sym length by +1 relative to NL.
            # Requiring len_after_gt == len_nl + 1 guarantees strict equal token length within BOTH Regime B and Regime C.
            if len_after_gt != len_nl + 1:
                return False, len_after_gt, f"nl_vs_sym_offset_mismatch (nl={len_nl}, sym={len_after_gt})"
            if self.counter.count(f" {entity},") - c_sp_ent != 1:
                return False, len_after_gt, "nl_comma_bpe_merge"
            if self.counter.count(f" {entity}.") - c_sp_ent != 1:
                return False, len_after_gt, "nl_period_bpe_merge"
            return True, len_nl, "ok"

        return True, len_after_gt, "ok"


# ==============================================================================
# Main Pipeline Orchestrator
# ==============================================================================
def run_token_audit(
    models_cfg_path: str | Path = "configs/models.yaml",
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
) -> Dict[str, Any]:
    load_dotenv()

    with Path(models_cfg_path).open("r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)
    with Path(exp_cfg_path).open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    exp_id = exp_cfg["experiment_meta"]["exp_id"]
    seed = int(exp_cfg["experiment_meta"]["seed"])
    logger = init_logger(
        exp_id=f"{exp_id}_vocab_audit",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[models_cfg_path, exp_cfg_path, runtime_cfg_path],
    )

    active_key = models_cfg["active_model"]
    model_spec = models_cfg["models"][active_key]
    protocol = models_cfg["stateless_protocol"]
    audit_net = model_spec["tokenizer_audit"]

    api_key_env = model_spec["api_key_env"]
    api_key = os.getenv(api_key_env)
    if not api_key:
        logger.error("token_auditor", "missing_api_key", f"Environment variable {api_key_env} is not set.")
        logger.finalize(status="failed")
        raise EnvironmentError(f"Missing API key in environment: {api_key_env}")

    counter = GeminiTokenCounter(
        model_id=model_spec["model_id"],
        api_key=api_key,
        cache_path=audit_net["cache_file"],
        max_retries=int(protocol["max_retries"]),
        backoff_base_sec=float(protocol["backoff_base_sec"]),
        batch_sleep_sec=float(audit_net.get("batch_sleep_sec", 0.05)),
        logger=logger,
    )

    logger.info(
        stage="token_auditor",
        event="cache_loaded",
        message=f"Loaded {len(counter._cache)} cached token counts from {audit_net['cache_file']}",
    )

    b_cfg = exp_cfg["vocab_audit"]["boundary_checks"]
    auditor = TokenBoundaryAuditor(
        counter=counter,
        check_leading_space=bool(b_cfg["enforce_leading_space_symmetry"]),
        check_symbol_isolation=bool(b_cfg["enforce_symbol_isolation"]),
        check_nl_punctuation=bool(b_cfg["enforce_nl_punctuation_symmetry"]),
    )

    max_workers = int(audit_net.get("max_workers", 8))

    # ------------------------------------------------------------------
    # Part 1: Audit Nonce Words for Regime A (1-token & 2-token buckets)
    # ------------------------------------------------------------------
    nonce_cfg = exp_cfg["vocab_audit"]["nonce_settings"]
    nonce_buckets: List[int] = [int(b) for b in nonce_cfg["buckets"]]
    target_per_bucket = int(nonce_cfg["target_per_bucket"])
    max_attempts = int(nonce_cfg["max_generation_attempts"])

    candidates = generate_nonce_candidates(seed=seed, limit=max_attempts)
    logger.info(
        stage="token_auditor",
        event="nonce_audit_start",
        message=(
            f"Generated {len(candidates)} candidate nonce words; "
            f"auditing for buckets={nonce_buckets}, target={target_per_bucket}/bucket"
        ),
    )

    buckets_collected: Dict[int, List[str]] = {b: [] for b in nonce_buckets}
    rejection_stats: Dict[str, int] = {}

    chunk_size = 50
    t_start = time.monotonic()
    scanned = 0

    for start_idx in range(0, len(candidates), chunk_size):
        if all(len(buckets_collected[b]) >= target_per_bucket for b in nonce_buckets):
            break

        batch = candidates[start_idx : start_idx + chunk_size]
        results_batch: List[Tuple[str, bool, int, str]] = []

        for batch_attempt in range(3):
            pool = ThreadPoolExecutor(max_workers=max_workers)
            future_map = {pool.submit(auditor.audit_symbol_item, w): w for w in batch}
            results_batch = []
            try:
                for fut in as_completed(future_map, timeout=300):
                    w = future_map[fut]
                    ok, tok_len, reason = fut.result()
                    results_batch.append((w, ok, tok_len, reason))
                pool.shutdown(wait=True)
                break
            except TimeoutError as exc:
                pool.shutdown(wait=False, cancel_futures=True)
                counter.flush_cache()
                if batch_attempt < 2:
                    logger.warning(
                        stage="token_auditor",
                        event="batch_timeout_retry",
                        message=f"Batch at {start_idx} hit transient 503/timeout; flushed cache and retrying ({batch_attempt + 1}/2)...",
                    )
                    time.sleep(10)
                else:
                    logger.error(
                        stage="token_auditor",
                        event="batch_timeout",
                        message=f"Batch starting at index {start_idx} timed out after retries.",
                    )
                    logger.finalize(status="failed")
                    raise RuntimeError("Gemini count_tokens batch timed out after retries.") from exc

        order_lookup = {w: idx for idx, w in enumerate(batch)}
        results_batch.sort(key=lambda x: order_lookup[x[0]])

        for w, ok, tok_len, reason in results_batch:
            scanned += 1
            if not ok:
                key = reason.split(" ")[0]
                rejection_stats[key] = rejection_stats.get(key, 0) + 1
                continue
            if tok_len in buckets_collected and len(buckets_collected[tok_len]) < target_per_bucket:
                buckets_collected[tok_len].append(w)

        elapsed = max(time.monotonic() - t_start, 1e-3)
        rate = scanned / elapsed
        progress_str = ", ".join(f"{b}-tok: {len(buckets_collected[b])}/{target_per_bucket}" for b in nonce_buckets)
        logger.info(
            stage="token_auditor",
            event="nonce_audit_progress",
            message=(
                f"Scanned {scanned}/{len(candidates)} ({rate:.1f} words/s) | "
                f"{progress_str} | live_api={counter.live_calls}, cache_hit={counter.cache_hits} | "
                f"rejects={rejection_stats}"
            ),
        )

    counter.flush_cache()

    for b in nonce_buckets:
        if len(buckets_collected[b]) < target_per_bucket:
            logger.log_audit_anomaly(
                stage="token_auditor",
                anomaly_type="insufficient_nonce_vocab",
                message=f"Bucket {b}-tok only collected {len(buckets_collected[b])}/{target_per_bucket} valid nonce words.",
                data={"bucket": b, "collected": len(buckets_collected[b]), "target": target_per_bucket},
            )

    out_1tok = Path(exp_cfg["vocab_audit"]["nonce_1tok_file"])
    out_2tok = Path(exp_cfg["vocab_audit"]["nonce_2tok_file"])
    out_1tok.parent.mkdir(parents=True, exist_ok=True)

    now_iso = datetime.now(timezone.utc).isoformat()
    for bucket_len, out_path in [(1, out_1tok), (2, out_2tok)]:
        if bucket_len not in buckets_collected:
            continue
        payload = {
            "meta": {
                "model_id": model_spec["model_id"],
                "token_length": bucket_len,
                "count": len(buckets_collected[bucket_len]),
                "seed": seed,
                "created_at_utc": now_iso,
            },
            "words": buckets_collected[bucket_len],
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(
        stage="token_auditor",
        event="nonce_audit_done",
        message=(
            f"Nonce vocab saved: 1-tok={len(buckets_collected.get(1, []))}, "
            f"2-tok={len(buckets_collected.get(2, []))}. Rejections={rejection_stats}"
        ),
        data={"rejections": rejection_stats},
    )

    # ------------------------------------------------------------------
    # Part 2: Audit 12-Domain Academic Entities for Regime B & Regime C
    # ------------------------------------------------------------------
    ent_cfg = exp_cfg["vocab_audit"]["entity_settings"]
    ent_buckets: List[int] = [int(b) for b in ent_cfg["buckets"]]
    min_per_domain_bucket = int(ent_cfg["min_per_domain_bucket"])

    aligned_domains: Dict[str, Dict[str, List[str]]] = {}
    ent_rejections: Dict[str, int] = {}

    seed_entities_path = exp_cfg["vocab_audit"]["seed_entities_file"]
    seed_domain_entities = load_seed_domain_entities(seed_entities_path)

    total_domains = len(seed_domain_entities)
    for d_idx, (domain, entities) in enumerate(seed_domain_entities.items(), start=1):
        domain_map: Dict[str, List[str]] = {f"{b}_tok": [] for b in ent_buckets}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {pool.submit(auditor.audit_real_entity, ent): ent for ent in entities}
            res_list: List[Tuple[str, bool, int, str]] = []
            try:
                for fut in as_completed(future_map, timeout=300):
                    ent = future_map[fut]
                    ok, tok_len, reason = fut.result()
                    res_list.append((ent, ok, tok_len, reason))
            except TimeoutError as exc:
                logger.error(
                    stage="token_auditor",
                    event="domain_timeout",
                    message=f"Domain '{domain}' timed out after 300s.",
                )
                counter.flush_cache()
                logger.finalize(status="failed")
                raise RuntimeError(f"Gemini count_tokens timed out on domain {domain}.") from exc

        order_lookup = {ent: idx for idx, ent in enumerate(entities)}
        res_list.sort(key=lambda x: order_lookup[x[0]])

        for ent, ok, tok_len, reason in res_list:
            if not ok:
                key = reason.split(" ")[0]
                ent_rejections[key] = ent_rejections.get(key, 0) + 1
                logger.debug(
                    stage="token_auditor",
                    event="entity_rejected",
                    message=f"Rejected entity '{ent}' in domain '{domain}': {reason}",
                )
                continue
            if tok_len in ent_buckets:
                domain_map[f"{tok_len}_tok"].append(ent)

        aligned_domains[domain] = domain_map
        counts_str = ", ".join(f"{b}_tok={len(domain_map[f'{b}_tok'])}" for b in ent_buckets)
        logger.info(
            stage="token_auditor",
            event="domain_audit_progress",
            message=f"Domain [{d_idx}/{total_domains}] {domain}: {counts_str}",
        )

        for b in ent_buckets:
            cnt = len(domain_map[f"{b}_tok"])
            if cnt < min_per_domain_bucket:
                logger.log_audit_anomaly(
                    stage="token_auditor",
                    anomaly_type="insufficient_domain_entities",
                    message=f"Domain '{domain}' bucket {b}_tok has {cnt} entities (< min {min_per_domain_bucket}).",
                    data={"domain": domain, "bucket": b, "count": cnt, "min_required": min_per_domain_bucket},
                )

    counter.flush_cache()

    out_entities = Path(exp_cfg["vocab_audit"]["entities_aligned_file"])
    out_entities.parent.mkdir(parents=True, exist_ok=True)
    entities_payload = {
        "meta": {
            "model_id": model_spec["model_id"],
            "buckets": ent_buckets,
            "num_domains": len(aligned_domains),
            "created_at_utc": now_iso,
        },
        "domains": aligned_domains,
    }
    with out_entities.open("w", encoding="utf-8") as f:
        json.dump(entities_payload, f, indent=2, ensure_ascii=False)

    logger.info(
        stage="token_auditor",
        event="entity_audit_done",
        message=f"Aligned entities saved across {len(aligned_domains)} domains. Rejections={ent_rejections}",
        data={"rejections": ent_rejections},
    )

    logger.register_artifacts([out_1tok, out_2tok, out_entities])
    manifest = logger.finalize(status="completed")
    return manifest


if __name__ == "__main__":
    run_token_audit()