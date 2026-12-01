"""
Deterministic, thread-safe, crash-resilient inference response cache (Step 7).

Stores raw Gemini generation responses (including candidate text and token-level
top-k logprobs) in an append-only JSONL store indexed in memory by a canonical
SHA-256 request fingerprint.

Guarantees:
  - Immediate per-request persistence (zero data loss on transient 503/interrupts).
  - Strict cache invalidation if model, prompt, temperature, max_tokens, logprobs,
    or stop_sequences change.
  - Thread-safe concurrent reads and writes for multi-worker inference.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_request_key(
    *,
    model_name: str,
    prompt_text: str,
    temperature: float,
    max_output_tokens: int,
    response_logprobs: bool,
    logprobs_k: int,
    stop_sequences: Optional[List[str]] = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for an inference request."""
    payload = {
        "model_name": model_name,
        "prompt_text": prompt_text,
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "response_logprobs": bool(response_logprobs),
        "logprobs_k": int(logprobs_k),
        "stop_sequences": list(stop_sequences) if stop_sequences else [],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class InferenceResponseCache:
    """Thread-safe append-only JSONL cache for Gemini inference responses."""

    def __init__(self, cache_file: str | Path = "cache/inference_responses_gemini35.jsonl") -> None:
        self.cache_path = Path(cache_file)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._store: Dict[str, Dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.cache_path.is_file():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    req_key = entry.get("request_key")
                    if req_key and "response" in entry:
                        self._store[req_key] = entry["response"]
                except json.JSONDecodeError:
                    # Ignore a potentially truncated trailing line from an abrupt process kill
                    continue

    def get(self, request_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            val = self._store.get(request_key)
            if val is not None:
                self.hits += 1
                return val
            self.misses += 1
            return None

    def put(
        self,
        request_key: str,
        response_payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        record = {
            "request_key": request_key,
            "cached_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "response": response_payload,
        }
        serialized = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self._store[request_key] = response_payload
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(serialized)
                f.flush()
            self.writes += 1

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "cached_entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "writes": self.writes,
            }