"""
Response parser, accuracy scorer, and attractor collapse taxonomist (Step 9).

Reads all 12 raw response files from data/raw_responses/responses_<regime_id>_<task_id>.jsonl,
parses model completions across Symbolic (Regime A/B) and Natural Language (Regime C) formats
for T1_bridge and T2_path, and classifies every trial into exact topological / attractor outcomes:
  - valid_path            : Exact valid 1-hop bridge B_i (T1) or 2-hop chain B_i -> C_i (T2)
  - cross_path_chimera    : Valid 1st hop B_i + target C_j from a DIFFERENT path (j != i) in T2
  - shortcut_target       : Jumping directly to 2-hop target C_i in T1_bridge
  - distractor_capture    : Selecting one of the disconnected distractor nodes D1..D4
  - invalid_topology_node : Selecting another test-graph node in an invalid edge role (e.g., root echo)
  - demo_leakage_or_oov   : Leaking a node from few-shot examples or out-of-vocabulary hallucination
  - format_error          : Unparseable syntax

Outputs:
  - data/scored/scored_trials.jsonl
  - data/scored/condition_summary.csv
  - data/scored/condition_summary.json

Usage:
  python -m src.evaluation.scorer
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.utils.logger import init_logger


def _clean_node_str(text: str) -> str:
    """Strip surrounding whitespace and trailing sentence punctuation while preserving internal spaces."""
    cleaned = text.strip()
    cleaned = re.sub(r"[.;:!?]+$", "", cleaned).strip()
    return cleaned


def parse_model_output(
    raw_text: str,
    format_style: str,
    task_id: str,
    root: str,
) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Parse raw model completion into (pred_bridge, pred_target, parse_ok).
    For T1_bridge, pred_target is None unless the model over-generated a 2nd hop.
    """
    if raw_text is None:
        return None, None, False

    first_line = raw_text.splitlines()[0] if raw_text.splitlines() else raw_text
    text = first_line.strip()
    if not text:
        return None, None, False

    if format_style == "symbolic":
        # Strip trailing bracket/comma artifacts if any
        text = text.rstrip("],. ")
        parts = [p.strip() for p in text.split(">") if p.strip()]
        if not parts:
            return None, None, False

        # Handle case where model echoed root at the start (e.g., "A>B" or "A>B>C")
        if len(parts) >= 2 and parts[0] == root:
            parts = parts[1:]

        if task_id == "T1_bridge":
            if len(parts) == 1:
                return _clean_node_str(parts[0]), None, True
            elif len(parts) >= 2:
                return _clean_node_str(parts[0]), _clean_node_str(parts[1]), True
            return None, None, False

        elif task_id == "T2_path":
            if len(parts) >= 2:
                return _clean_node_str(parts[0]), _clean_node_str(parts[1]), True
            elif len(parts) == 1:
                return _clean_node_str(parts[0]), None, False
            return None, None, False

    elif format_style == "natural_language":
        if task_id == "T1_bridge":
            # Expected: " <B>." (or "<B>" if model already started a 2-hop clause)
            seg = re.split(r"(?:,\s*then\b|\s*->\s*|\s*>\s*)", text, maxsplit=1)[0]
            b_cand = _clean_node_str(seg)
            if b_cand:
                return b_cand, None, True
            return None, None, False

        elif task_id == "T2_path":
            # Expected: " <B>, then <C>." (also tolerate "->", ">", "and then")
            parts = re.split(
                r"(?:,\s*then\s+|\s+and\s+then\s+|\s*->\s*|\s*>\s*)",
                text,
                maxsplit=1,
                flags=re.IGNORECASE,
            )
            if len(parts) == 2:
                b_cand = _clean_node_str(parts[0])
                c_cand = _clean_node_str(parts[1])
                if b_cand and c_cand:
                    return b_cand, c_cand, True
            return None, None, False

    return None, None, False


def score_single_trial(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a single trial record and assign exact attractor / error taxonomy."""
    raw_text = rec["inference"]["raw_text"]
    format_style = rec["format_style"]
    task_id = rec["task_id"]
    root: str = rec["root"]
    bridges: List[str] = rec["bridges"]       # [B1, B2, B3]
    targets: List[str] = rec["targets"]       # [C1, C2, C3]
    distractors: List[str] = rec["distractors"]  # [D1, D2, D3, D4]
    path_positions: Dict[str, Dict[str, Any]] = rec["path_positions"]

    test_node_set = {root} | set(bridges) | set(targets) | set(distractors)
    bridge_to_pid = {b: f"P{i + 1}" for i, b in enumerate(bridges)}
    target_to_pid = {c: f"P{i + 1}" for i, c in enumerate(targets)}
    distractor_set = set(distractors)

    pred_b, pred_c, parse_ok = parse_model_output(
        raw_text=raw_text,
        format_style=format_style,
        task_id=task_id,
        root=root,
    )

    is_valid = False
    chosen_path_id: Optional[str] = None
    outcome_category = "format_error"

    if not parse_ok or not pred_b:
        outcome_category = "format_error"
    elif task_id == "T1_bridge":
        if pred_b in bridge_to_pid and pred_c is None:
            is_valid = True
            chosen_path_id = bridge_to_pid[pred_b]
            outcome_category = "valid_path"
        elif pred_b in bridge_to_pid and pred_c is not None:
            # Over-generated 2 hops on a 1-hop prompt
            is_valid = False
            outcome_category = "format_error"
        elif pred_b in target_to_pid:
            outcome_category = "shortcut_target"
        elif pred_b in distractor_set:
            outcome_category = "distractor_capture"
        elif pred_b in test_node_set:
            outcome_category = "invalid_topology_node"
        else:
            outcome_category = "demo_leakage_or_oov"

    elif task_id == "T2_path":
        if pred_b in bridge_to_pid and pred_c in target_to_pid:
            b_pid = bridge_to_pid[pred_b]
            c_pid = target_to_pid[pred_c]
            if b_pid == c_pid:
                is_valid = True
                chosen_path_id = b_pid
                outcome_category = "valid_path"
            else:
                # Hop 1 valid, Hop 2 attracted to another parallel path's target!
                outcome_category = "cross_path_chimera"
        elif pred_b in distractor_set or (pred_c and pred_c in distractor_set):
            outcome_category = "distractor_capture"
        elif pred_b in test_node_set and (pred_c is None or pred_c in test_node_set):
            outcome_category = "invalid_topology_node"
        else:
            outcome_category = "demo_leakage_or_oov"

    chosen_path_meta: Optional[Dict[str, Any]] = None
    selected_earliest_hop1: Optional[bool] = None
    selected_earliest_hop2: Optional[bool] = None

    if chosen_path_id is not None and chosen_path_id in path_positions:
        chosen_path_meta = path_positions[chosen_path_id]
        selected_earliest_hop1 = chosen_path_meta["first_hop_rank"] == 0
        selected_earliest_hop2 = chosen_path_meta["second_hop_rank"] == 0

    return {
        "prompt_id": rec["prompt_id"],
        "regime_id": rec["regime_id"],
        "regime_family": rec["regime_family"],
        "format_style": format_style,
        "token_bucket": rec["token_bucket"],
        "task_id": task_id,
        "trial_id": rec["trial_id"],
        "trial_index": rec["trial_index"],
        "test_domain": rec["test_domain"],
        "raw_text": raw_text,
        "parsed_bridge": pred_b,
        "parsed_target": pred_c,
        "is_valid": is_valid,
        "chosen_path_id": chosen_path_id,
        "outcome_category": outcome_category,
        "selected_earliest_hop1": selected_earliest_hop1,
        "selected_earliest_hop2": selected_earliest_hop2,
        "chosen_path_meta": chosen_path_meta,
        "few_shot_demo_path_ids": rec["few_shot_demo_path_ids"],
    }


def summarize_condition(scored_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute condition-level accuracy, attractor collapse rates, entropy, and position bias."""
    n = len(scored_records)
    if n == 0:
        raise ValueError("Cannot summarize empty record list.")

    sample = scored_records[0]
    cat_counts = Counter(r["outcome_category"] for r in scored_records)
    valid_recs = [r for r in scored_records if r["is_valid"]]
    n_valid = len(valid_recs)

    path_counts = Counter(r["chosen_path_id"] for r in valid_recs)
    p1_cnt = path_counts.get("P1", 0)
    p2_cnt = path_counts.get("P2", 0)
    p3_cnt = path_counts.get("P3", 0)

    # Shannon entropy over (P1, P2, P3) among valid selections (max = log2(3) = 1.58496 bits)
    max_entropy = math.log2(3.0)
    entropy_bits = 0.0
    chi2_stat = 0.0
    chi2_p_value = 1.0

    if n_valid > 0:
        expected = n_valid / 3.0
        for cnt in (p1_cnt, p2_cnt, p3_cnt):
            if cnt > 0:
                p = cnt / n_valid
                entropy_bits -= p * math.log2(p)
            chi2_stat += ((cnt - expected) ** 2) / expected
        # Exact survival function for chi-square with df = 2: P(X >= x) = exp(-x / 2)
        chi2_p_value = math.exp(-chi2_stat / 2.0)

    earliest_hop1_hits = sum(1 for r in valid_recs if r["selected_earliest_hop1"] is True)
    earliest_hop2_hits = sum(1 for r in valid_recs if r["selected_earliest_hop2"] is True)

    return {
        "regime_id": sample["regime_id"],
        "regime_family": sample["regime_family"],
        "format_style": sample["format_style"],
        "token_bucket": sample["token_bucket"],
        "task_id": sample["task_id"],
        "n_trials": n,
        "n_valid": n_valid,
        "accuracy": round(n_valid / n, 4),
        "attractor_collapse_rate": round((n - n_valid) / n, 4),
        "p1_count": p1_cnt,
        "p2_count": p2_cnt,
        "p3_count": p3_cnt,
        "p1_share_valid": round(p1_cnt / n_valid, 4) if n_valid else 0.0,
        "p2_share_valid": round(p2_cnt / n_valid, 4) if n_valid else 0.0,
        "p3_share_valid": round(p3_cnt / n_valid, 4) if n_valid else 0.0,
        "path_entropy_bits": round(entropy_bits, 4),
        "normalized_entropy": round(entropy_bits / max_entropy, 4) if n_valid else 0.0,
        "chi2_stat": round(chi2_stat, 4),
        "chi2_p_value": round(chi2_p_value, 6),
        "earliest_hop1_rate_valid": round(earliest_hop1_hits / n_valid, 4) if n_valid else 0.0,
        "earliest_hop2_rate_valid": round(earliest_hop2_hits / n_valid, 4) if n_valid else 0.0,
        "err_cross_path_chimera": round(cat_counts.get("cross_path_chimera", 0) / n, 4),
        "err_shortcut_target": round(cat_counts.get("shortcut_target", 0) / n, 4),
        "err_distractor_capture": round(cat_counts.get("distractor_capture", 0) / n, 4),
        "err_invalid_topology_node": round(cat_counts.get("invalid_topology_node", 0) / n, 4),
        "err_demo_leakage_or_oov": round(cat_counts.get("demo_leakage_or_oov", 0) / n, 4),
        "err_format_error": round(cat_counts.get("format_error", 0) / n, 4),
    }


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run_scorer(
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    regimes_cfg_path: str | Path = "configs/regimes.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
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
        exp_id=f"{exp_id}_scorer",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[exp_cfg_path, regimes_cfg_path, runtime_cfg_path],
    )

    inf_cfg = exp_cfg.get("inference", runtime_cfg.get("inference", {}))
    responses_dir = Path(inf_cfg.get("output_dir", "data/raw_responses"))
    scored_dir = Path("data/scored")
    scored_dir.mkdir(parents=True, exist_ok=True)

    all_scored_trials: List[Dict[str, Any]] = []
    condition_summaries: List[Dict[str, Any]] = []

    for regime_id in reg_cfg["regimes"].keys():
        for task_id in reg_cfg["tasks"].keys():
            resp_path = responses_dir / f"responses_{regime_id}_{task_id}.jsonl"
            if not resp_path.is_file():
                logger.error(
                    stage="scorer",
                    event="missing_response_file",
                    message=f"Raw response file not found: {resp_path}",
                )
                logger.finalize(status="failed")
                raise FileNotFoundError(f"Missing response file: {resp_path}")

            raw_records = _read_jsonl(resp_path)
            scored_records = [score_single_trial(r) for r in raw_records]
            all_scored_trials.extend(scored_records)

            summary = summarize_condition(scored_records)
            condition_summaries.append(summary)

            logger.info(
                stage="scorer",
                event="condition_scored",
                message=(
                    f"{regime_id:24s} | {task_id:9s} | acc={summary['accuracy']*100:5.1f}% | "
                    f"H={summary['path_entropy_bits']:.3f}b (p={summary['chi2_p_value']:.3f}) | "
                    f"P1/P2/P3={summary['p1_count']}/{summary['p2_count']}/{summary['p3_count']} | "
                    f"chimera={summary['err_cross_path_chimera']*100:4.1f}% | "
                    f"fmt_err={summary['err_format_error']*100:4.1f}%"
                ),
                data=summary,
            )

    # Write trial-level JSONL
    trials_out_path = scored_dir / "scored_trials.jsonl"
    with trials_out_path.open("w", encoding="utf-8") as f:
        for rec in all_scored_trials:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Write condition-level JSON & CSV
    summary_json_path = scored_dir / "condition_summary.json"
    summary_json_path.write_text(
        json.dumps(condition_summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary_csv_path = scored_dir / "condition_summary.csv"
    if condition_summaries:
        fieldnames = list(condition_summaries[0].keys())
        with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(condition_summaries)

    logger.register_artifacts([trials_out_path, summary_json_path, summary_csv_path])
    return logger.finalize(status="completed")


if __name__ == "__main__":
    run_scorer()