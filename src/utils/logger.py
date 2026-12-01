"""
Structured experiment logger and reproducibility manifest tracker.

Outputs per run under `<logs_dir>/run_<YYYYMMDD_HHMMSS>_<exp_id>/`:
  - manifest.json : Git state, config/artifact SHA256 hashes, runtime counters
  - run.log       : Human-readable full execution log (UTF-8)
  - warnings.log  : Filtered WARNING/ERROR log for rapid post-run inspection
  - events.jsonl  : Line-delimited JSON audit stream for programmatic analysis
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


_ANSI_COLORS = {
    "DEBUG": "\033[36m",     # Cyan
    "INFO": "\033[32m",      # Green
    "WARNING": "\033[33m",   # Yellow
    "ERROR": "\033[31m",     # Red
    "CRITICAL": "\033[35m",  # Magenta
    "RESET": "\033[0m",
}


class _ConsoleFormatter(logging.Formatter):
    def __init__(self, use_color: bool = True) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        )
        self.use_color = use_color and sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        if not self.use_color:
            return formatted
        color = _ANSI_COLORS.get(record.levelname, "")
        reset = _ANSI_COLORS["RESET"] if color else ""
        return f"{color}{formatted}{reset}"


def compute_file_sha256(file_path: Union[str, Path]) -> Optional[str]:
    """Compute SHA256 hex digest of a file; return None if file does not exist."""
    path = Path(file_path)
    if not path.is_file():
        return None
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_runtime_config(config_path: Union[str, Path] = "configs/runtime.yaml") -> Dict[str, Any]:
    """Load runtime YAML configuration with safe defaults."""
    defaults: Dict[str, Any] = {
        "runtime": {
            "logs_dir": "logs",
            "cache_dir": "cache",
            "use_cache": True,
            "console_level": "INFO",
            "file_level": "DEBUG",
            "use_color": True,
            "capture_git_state": True,
            "strict_audit_mode": False,
        },
        "thresholds": {
            "max_api_error_rate": 0.05,
            "max_noise_rate": 0.15,
            "warn_on_logprobs_miss": True,
        },
    }
    path = Path(config_path)
    if not path.is_file() or yaml is None:
        return defaults

    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    for section in ("runtime", "thresholds"):
        if section in loaded and isinstance(loaded[section], dict):
            defaults[section].update(loaded[section])
    return defaults


def _capture_git_metadata() -> Dict[str, Any]:
    """Safely capture current Git commit hash, branch, and dirty flag."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
        return {
            "commit": commit,
            "branch": branch,
            "is_dirty": bool(status),
        }
    except Exception as exc:  # pragma: no cover
        return {"commit": None, "branch": None, "is_dirty": None, "error": str(exc)}


class ExperimentLogger:
    """Thread-safe structured logger and reproducibility manifest manager."""

    def __init__(
        self,
        exp_id: str,
        runtime_cfg: Optional[Dict[str, Any]] = None,
        config_paths: Optional[Iterable[Union[str, Path]]] = None,
    ) -> None:
        self.cfg = runtime_cfg or load_runtime_config()
        rt = self.cfg["runtime"]
        self.thresholds = self.cfg["thresholds"]

        self.exp_id = exp_id
        self.start_time = datetime.now(timezone.utc)
        ts_slug = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"run_{ts_slug}_{exp_id}"

        self.run_dir = Path(rt["logs_dir"]) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.run_dir / "manifest.json"
        self.run_log_path = self.run_dir / "run.log"
        self.warnings_log_path = self.run_dir / "warnings.log"
        self.events_path = self.run_dir / "events.jsonl"

        self.strict_audit_mode = bool(rt.get("strict_audit_mode", False))
        self._lock = threading.Lock()
        self._events_fp = self.events_path.open("a", encoding="utf-8", buffering=1)

        self.counters: Dict[str, int] = {
            "info": 0,
            "warning": 0,
            "error": 0,
            "audit_anomalies": 0,
            "api_calls_total": 0,
            "api_calls_live": 0,
            "cache_hits": 0,
            "api_retries": 0,
            "api_errors": 0,
            "logprobs_missing": 0,
        }

        self._logger = self._build_python_logger(
            console_level=rt.get("console_level", "INFO"),
            file_level=rt.get("file_level", "DEBUG"),
            use_color=bool(rt.get("use_color", True)),
        )

        self.manifest: Dict[str, Any] = {
            "run_id": self.run_id,
            "exp_id": self.exp_id,
            "status": "running",
            "started_at_utc": self.start_time.isoformat(),
            "finished_at_utc": None,
            "environment": {
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "cwd": os.getcwd(),
            },
            "git": _capture_git_metadata() if rt.get("capture_git_state", True) else None,
            "artifact_hashes": {},
            "summary_counters": self.counters,
        }

        if config_paths:
            self.register_artifacts(config_paths)
        else:
            self._write_manifest()

        self.info(
            stage="logger",
            event="run_initialized",
            message=f"Initialized run {self.run_id} -> {self.run_dir}",
            data={"git_commit": (self.manifest.get("git") or {}).get("commit")},
        )

    def _build_python_logger(
        self,
        console_level: str,
        file_level: str,
        use_color: bool,
    ) -> logging.Logger:
        logger = logging.getLogger(f"pairwise_eval.{self.run_id}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.handlers.clear()

        # 1. Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(getattr(logging, console_level.upper(), logging.INFO))
        ch.setFormatter(_ConsoleFormatter(use_color=use_color))
        logger.addHandler(ch)

        # 2. Full plain-text log file
        plain_fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(self.run_log_path, encoding="utf-8")
        fh.setLevel(getattr(logging, file_level.upper(), logging.DEBUG))
        fh.setFormatter(plain_fmt)
        logger.addHandler(fh)

        # 3. Warnings & errors dedicated sink
        wh = logging.FileHandler(self.warnings_log_path, encoding="utf-8")
        wh.setLevel(logging.WARNING)
        wh.setFormatter(plain_fmt)
        logger.addHandler(wh)

        return logger

    def register_artifacts(self, paths: Iterable[Union[str, Path]]) -> None:
        """Record SHA256 hashes of config, vocab, or dataset files in manifest.json."""
        with self._lock:
            for p in paths:
                path_str = str(Path(p).as_posix())
                self.manifest["artifact_hashes"][path_str] = compute_file_sha256(p)
            self._write_manifest()

    def _write_manifest(self) -> None:
        self.manifest["summary_counters"] = dict(self.counters)
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2, ensure_ascii=False)

    def log_event(
        self,
        level: str,
        stage: str,
        event: str,
        message: str,
        sample_id: Optional[str] = None,
        model: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Write an event simultaneously to human logs and events.jsonl."""
        lvl = level.upper()
        prefix_parts = [f"[{stage}]"]
        if model:
            prefix_parts.append(f"[{model}]")
        if sample_id:
            prefix_parts.append(f"[{sample_id}]")
        human_msg = f"{''.join(prefix_parts)} {message}"

        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "level": lvl,
            "stage": stage,
            "event": event,
            "sample_id": sample_id,
            "model": model,
            "message": message,
            "data": data or {},
        }

        with self._lock:
            if lvl == "INFO":
                self.counters["info"] += 1
            elif lvl == "WARNING":
                self.counters["warning"] += 1
            elif lvl in ("ERROR", "CRITICAL"):
                self.counters["error"] += 1

            self._events_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_fn = getattr(self._logger, lvl.lower(), self._logger.info)
            log_fn(human_msg)

    def debug(
        self,
        stage: str,
        event: str,
        message: str,
        sample_id: Optional[str] = None,
        model: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event("DEBUG", stage, event, message, sample_id, model, data)

    def info(
        self,
        stage: str,
        event: str,
        message: str,
        sample_id: Optional[str] = None,
        model: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event("INFO", stage, event, message, sample_id, model, data)

    def warning(
        self,
        stage: str,
        event: str,
        message: str,
        sample_id: Optional[str] = None,
        model: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event("WARNING", stage, event, message, sample_id, model, data)

    def error(
        self,
        stage: str,
        event: str,
        message: str,
        sample_id: Optional[str] = None,
        model: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event("ERROR", stage, event, message, sample_id, model, data)

    # ------------------------------------------------------------------
    # Domain-Specific Audit Helpers
    # ------------------------------------------------------------------

    def log_audit_anomaly(
        self,
        stage: str,
        anomaly_type: str,
        message: str,
        sample_id: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Track data-generation or tokenizer alignment anomalies:
          - bpe_delimiter_merge
          - token_length_mismatch
          - vocab_overlap_detected
          - branch_index_imbalance
        """
        with self._lock:
            self.counters["audit_anomalies"] += 1
        self.warning(
            stage=stage,
            event=f"audit_anomaly:{anomaly_type}",
            message=message,
            sample_id=sample_id,
            data=data,
        )
        if self.strict_audit_mode:
            raise ValueError(f"[Strict Audit Failure] {anomaly_type}: {message}")

    def log_api_call(
        self,
        sample_id: str,
        model: str,
        regime: str,
        task: str,
        cache_hit: bool,
        status: str,
        latency_ms: float = 0.0,
        retries: int = 0,
        logprobs_missing: bool = False,
        error_msg: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record stateless API call outcome, cache status, latency, and logprob availability."""
        with self._lock:
            self.counters["api_calls_total"] += 1
            if cache_hit:
                self.counters["cache_hits"] += 1
            else:
                self.counters["api_calls_live"] += 1
            self.counters["api_retries"] += retries
            if status != "ok":
                self.counters["api_errors"] += 1
            if logprobs_missing:
                self.counters["logprobs_missing"] += 1

        payload: Dict[str, Any] = {
            "regime": regime,
            "task": task,
            "cache_hit": cache_hit,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "retries": retries,
            "logprobs_missing": logprobs_missing,
        }
        if error_msg:
            payload["error_msg"] = error_msg
        if extra:
            payload.update(extra)

        if status != "ok":
            self.error(
                stage="api_client",
                event="api_call_failed",
                message=f"API request failed ({regime}/{task}): {error_msg}",
                sample_id=sample_id,
                model=model,
                data=payload,
            )
        elif logprobs_missing and self.thresholds.get("warn_on_logprobs_miss", True):
            self.warning(
                stage="api_client",
                event="logprobs_missing",
                message=f"Logprobs unavailable or truncated ({regime}/{task})",
                sample_id=sample_id,
                model=model,
                data=payload,
            )
        else:
            src_tag = "CACHE" if cache_hit else f"LIVE {latency_ms:.0f}ms"
            self.debug(
                stage="api_client",
                event="api_call_ok",
                message=f"Completed {regime}/{task} [{src_tag}]",
                sample_id=sample_id,
                model=model,
                data=payload,
            )

    def finalize(self, status: str = "completed") -> Dict[str, Any]:
        """Flush logs, evaluate health thresholds, and seal manifest.json."""
        total = self.counters["api_calls_total"]
        if total > 0:
            err_rate = self.counters["api_errors"] / total
            max_err = float(self.thresholds.get("max_api_error_rate", 0.05))
            if err_rate > max_err:
                self.warning(
                    stage="logger",
                    event="threshold_exceeded",
                    message=f"API error rate {err_rate:.2%} exceeded threshold {max_err:.2%}",
                    data={"api_errors": self.counters["api_errors"], "api_calls_total": total},
                )

        self.info(
            stage="logger",
            event="run_finalized",
            message=f"Run {self.run_id} finished with status='{status}'. Counters: {self.counters}",
            data={"counters": dict(self.counters)},
        )

        with self._lock:
            self.manifest["status"] = status
            self.manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            self._write_manifest()
            self._events_fp.flush()
            self._events_fp.close()
            for handler in list(self._logger.handlers):
                handler.flush()
                handler.close()
                self._logger.removeHandler(handler)

        return dict(self.manifest)


# ----------------------------------------------------------------------
# Module-level convenience accessor
# ----------------------------------------------------------------------
_ACTIVE_LOGGER: Optional[ExperimentLogger] = None


def init_logger(
    exp_id: str,
    runtime_cfg_path: Union[str, Path] = "configs/runtime.yaml",
    config_paths: Optional[Iterable[Union[str, Path]]] = None,
) -> ExperimentLogger:
    """Initialize and register the global active ExperimentLogger."""
    global _ACTIVE_LOGGER
    cfg = load_runtime_config(runtime_cfg_path)
    _ACTIVE_LOGGER = ExperimentLogger(exp_id=exp_id, runtime_cfg=cfg, config_paths=config_paths)
    return _ACTIVE_LOGGER


def get_logger() -> ExperimentLogger:
    """Return the active global ExperimentLogger, creating a fallback if uninitialized."""
    global _ACTIVE_LOGGER
    if _ACTIVE_LOGGER is None:
        _ACTIVE_LOGGER = ExperimentLogger(exp_id="default_session")
    return _ACTIVE_LOGGER