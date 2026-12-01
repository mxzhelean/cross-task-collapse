"""
Statistical attribution and attractor dynamics analyzer (Step 10).

Decomposes trial-level choices from data/scored/scored_trials.jsonl and data/prompts/*.jsonl
into four mechanistic dimensions:
  1. Positional Attractor Bias: Selection rates across presentation ranks (Rank 0 Earliest /
     Rank 1 Middle / Rank 2 Latest) for both 1st-hop (A->B) and 2nd-hop (B->C) edges.
  2. Syntactic Direction & Distance Bias: Conditional preference for forward-ordered chains
     (hop1_pos < hop2_pos) vs. backward-ordered chains (hop1_pos > hop2_pos).
  3. Cross-Regime & Cross-Task Basin Consistency: Agreement rate and Cohen's kappa when
     switching format (Semi-Synthetic Symbolic vs. Natural Language) or horizon (T1 vs. T2)
     on identical underlying graphs.
  4. Fine-Grained Error Anatomy: Exact breakdown and concrete examples of every failure mode.

Outputs:
  - data/analysis/attractor_attribution_report.json
  - data/analysis/attractor_summary_tables.md

Usage:
  python -m src.analysis.attribution
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from src.utils.logger import init_logger


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _chi2_uniform_3(c0: int, c1: int, c2: int) -> Tuple[float, float]:
    """Chi-square goodness-of-fit test against uniform (1/3, 1/3, 1/3) with df=2."""
    total = c0 + c1 + c2
    if total == 0:
        return 0.0, 1.0
    exp = total / 3.0
    stat = sum(((c - exp) ** 2) / exp for c in (c0, c1, c2))
    p_val = math.exp(-stat / 2.0)  # Exact survival function for chi2(df=2)
    return round(stat, 4), round(p_val, 6)


def _cohens_kappa_3class(pairs: List[Tuple[str, str]]) -> Tuple[float, float]:
    """Compute raw agreement and Cohen's kappa over 3 classes (P1, P2, P3)."""
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0
    classes = ("P1", "P2", "P3")
    agree = sum(1 for a, b in pairs if a == b)
    p_o = agree / n

    cnt_a = Counter(a for a, _ in pairs)
    cnt_b = Counter(b for _, b in pairs)
    p_e = sum((cnt_a[c] / n) * (cnt_b[c] / n) for c in classes)
    kappa = (p_o - p_e) / (1.0 - p_e) if p_e < 1.0 else 1.0
    return round(p_o, 4), round(kappa, 4)


def run_attribution_analysis(
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    regimes_cfg_path: str | Path = "configs/regimes.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
) -> Dict[str, Any]:
    with Path(exp_cfg_path).open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)
    with Path(regimes_cfg_path).open("r", encoding="utf-8") as f:
        reg_cfg = yaml.safe_load(f)

    exp_id = exp_cfg["experiment_meta"]["exp_id"]
    logger = init_logger(
        exp_id=f"{exp_id}_attribution",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[exp_cfg_path, regimes_cfg_path, runtime_cfg_path],
    )

    scored_path = Path("data/scored/scored_trials.jsonl")
    if not scored_path.is_file():
        logger.error(
            stage="attribution",
            event="missing_scored_trials",
            message=f"Scored trials file not found: {scored_path}",
        )
        logger.finalize(status="failed")
        raise FileNotFoundError(f"Missing scored trials file: {scored_path}")

    scored_trials = _read_jsonl(scored_path)

    # Load prompt metadata lookup for full candidate path positions per trial
    prompts_dir = Path(reg_cfg.get("output_dir", "data/prompts"))
    prompt_lookup: Dict[str, Dict[str, Any]] = {}
    for p_file in sorted(prompts_dir.glob("prompts_*.jsonl")):
        for rec in _read_jsonl(p_file):
            prompt_lookup[rec["prompt_id"]] = rec

    # Group scored trials by (regime_id, task_id) and index by (regime_id, task_id, trial_id)
    by_condition: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    trial_index_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for tr in scored_trials:
        key = (tr["regime_id"], tr["task_id"])
        by_condition[key].append(tr)
        trial_index_map[(tr["regime_id"], tr["task_id"], tr["trial_id"])] = tr

    # ------------------------------------------------------------------
    # 1 & 2. Positional & Edge-Direction Attractor Attribution per Condition
    # ------------------------------------------------------------------
    positional_table: List[Dict[str, Any]] = []
    error_breakdown_table: List[Dict[str, Any]] = []
    error_examples: List[Dict[str, Any]] = []

    for regime_id in reg_cfg["regimes"].keys():
        for task_id in reg_cfg["tasks"].keys():
            recs = by_condition[(regime_id, task_id)]
            valid_recs = [r for r in recs if r["is_valid"]]
            n_valid = len(valid_recs)

            hop1_rank_counts = Counter()
            hop2_rank_counts = Counter()
            demo3_rank_match = 0

            # Forward (hop1_pos < hop2_pos) vs. Backward (hop1_pos > hop2_pos) availability & selection
            fwd_available_paths = 0
            fwd_chosen_paths = 0
            bwd_available_paths = 0
            bwd_chosen_paths = 0

            for r in valid_recs:
                c_meta = r["chosen_path_meta"]
                hop1_rank_counts[c_meta["first_hop_rank"]] += 1
                hop2_rank_counts[c_meta["second_hop_rank"]] += 1

                p_rec = prompt_lookup[r["prompt_id"]]
                p_positions = p_rec["path_positions"]
                chosen_pid = r["chosen_path_id"]

                for pid, pinfo in p_positions.items():
                    if pinfo["hop1_pos"] < pinfo["hop2_pos"]:
                        fwd_available_paths += 1
                        if pid == chosen_pid:
                            fwd_chosen_paths += 1
                    else:
                        bwd_available_paths += 1
                        if pid == chosen_pid:
                            bwd_chosen_paths += 1

                # Check if chosen canonical path ID matches the 3rd (most recent) few-shot demo
                if r["few_shot_demo_path_ids"] and chosen_pid == r["few_shot_demo_path_ids"][-1]:
                    demo3_rank_match += 1

            h1_r0, h1_r1, h1_r2 = hop1_rank_counts[0], hop1_rank_counts[1], hop1_rank_counts[2]
            h2_r0, h2_r1, h2_r2 = hop2_rank_counts[0], hop2_rank_counts[1], hop2_rank_counts[2]
            h1_chi2, h1_p = _chi2_uniform_3(h1_r0, h1_r1, h1_r2)
            h2_chi2, h2_p = _chi2_uniform_3(h2_r0, h2_r1, h2_r2)

            fwd_select_prob = (fwd_chosen_paths / fwd_available_paths) if fwd_available_paths else 0.0
            bwd_select_prob = (bwd_chosen_paths / bwd_available_paths) if bwd_available_paths else 0.0

            pos_row = {
                "regime_id": regime_id,
                "task_id": task_id,
                "n_valid": n_valid,
                "hop1_earliest_r0_pct": round(100.0 * h1_r0 / n_valid, 1) if n_valid else 0.0,
                "hop1_middle_r1_pct": round(100.0 * h1_r1 / n_valid, 1) if n_valid else 0.0,
                "hop1_latest_r2_pct": round(100.0 * h1_r2 / n_valid, 1) if n_valid else 0.0,
                "hop1_pos_chi2": h1_chi2,
                "hop1_pos_p": h1_p,
                "hop2_earliest_r0_pct": round(100.0 * h2_r0 / n_valid, 1) if n_valid else 0.0,
                "hop2_middle_r1_pct": round(100.0 * h2_r1 / n_valid, 1) if n_valid else 0.0,
                "hop2_latest_r2_pct": round(100.0 * h2_r2 / n_valid, 1) if n_valid else 0.0,
                "hop2_pos_chi2": h2_chi2,
                "hop2_pos_p": h2_p,
                "fwd_chain_cond_prob": round(fwd_select_prob, 4),
                "bwd_chain_cond_prob": round(bwd_select_prob, 4),
                "last_demo_pid_copy_pct": round(100.0 * demo3_rank_match / n_valid, 1) if n_valid else 0.0,
            }
            positional_table.append(pos_row)

            # Error anatomy
            err_recs = [r for r in recs if not r["is_valid"]]
            err_cats = Counter(r["outcome_category"] for r in err_recs)
            error_breakdown_table.append(
                {
                    "regime_id": regime_id,
                    "task_id": task_id,
                    "total_errors": len(err_recs),
                    "distractor_capture": err_cats.get("distractor_capture", 0),
                    "shortcut_target": err_cats.get("shortcut_target", 0),
                    "invalid_topology_node": err_cats.get("invalid_topology_node", 0),
                    "demo_leakage_or_oov": err_cats.get("demo_leakage_or_oov", 0),
                    "cross_path_chimera": err_cats.get("cross_path_chimera", 0),
                    "format_error": err_cats.get("format_error", 0),
                }
            )
            for er in err_recs[:3]:
                error_examples.append(
                    {
                        "prompt_id": er["prompt_id"],
                        "outcome_category": er["outcome_category"],
                        "raw_text": er["raw_text"],
                        "parsed_bridge": er["parsed_bridge"],
                        "parsed_target": er["parsed_target"],
                    }
                )

    # ------------------------------------------------------------------
    # 3A. Cross-Regime Basin Consistency (Regime B Semi-Synthetic vs. Regime C NL)
    # ------------------------------------------------------------------
    cross_regime_consistency: List[Dict[str, Any]] = []
    for bucket_tag in ("2tok", "3tok"):
        for task_id in reg_cfg["tasks"].keys():
            semi_id = f"semi_synthetic_{bucket_tag}"
            nl_id = f"natural_language_{bucket_tag}"
            semi_recs = by_condition[(semi_id, task_id)]

            paired_valid: List[Tuple[str, str]] = []
            for s_rec in semi_recs:
                n_rec = trial_index_map[(nl_id, task_id, s_rec["trial_id"])]
                if s_rec["is_valid"] and n_rec["is_valid"]:
                    paired_valid.append((s_rec["chosen_path_id"], n_rec["chosen_path_id"]))

            agree_rate, kappa = _cohens_kappa_3class(paired_valid)
            cross_regime_consistency.append(
                {
                    "comparison": f"{semi_id} vs. {nl_id}",
                    "token_bucket": bucket_tag,
                    "task_id": task_id,
                    "n_both_valid": len(paired_valid),
                    "same_path_agreement_pct": round(agree_rate * 100.0, 1),
                    "cohens_kappa": kappa,
                }
            )

    # ------------------------------------------------------------------
    # 3B. Cross-Task Basin Consistency (T1_bridge vs. T2_path on Same Graph)
    # ------------------------------------------------------------------
    cross_task_consistency: List[Dict[str, Any]] = []
    for regime_id in reg_cfg["regimes"].keys():
        t1_recs = by_condition[(regime_id, "T1_bridge")]
        paired_valid_t: List[Tuple[str, str]] = []
        for t1_rec in t1_recs:
            t2_rec = trial_index_map[(regime_id, "T2_path", t1_rec["trial_id"])]
            if t1_rec["is_valid"] and t2_rec["is_valid"]:
                paired_valid_t.append((t1_rec["chosen_path_id"], t2_rec["chosen_path_id"]))

        agree_rate, kappa = _cohens_kappa_3class(paired_valid_t)
        cross_task_consistency.append(
            {
                "regime_id": regime_id,
                "n_both_valid": len(paired_valid_t),
                "t1_t2_same_path_pct": round(agree_rate * 100.0, 1),
                "cohens_kappa": kappa,
            }
        )

    # ------------------------------------------------------------------
    # Write JSON Report & Markdown Summary Tables
    # ------------------------------------------------------------------
    out_dir = Path("data/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    report_payload = {
        "experiment_id": exp_id,
        "positional_attribution": positional_table,
        "cross_regime_consistency": cross_regime_consistency,
        "cross_task_consistency": cross_task_consistency,
        "error_breakdown": error_breakdown_table,
        "sample_error_cases": error_examples,
    }

    report_json_path = out_dir / "attractor_attribution_report.json"
    report_json_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Build readable Markdown tables
    md_lines: List[str] = [
        "# Gemini 3.5 Flash-Lite Attractor Dynamics Attribution Report",
        "",
        "## 1. Edge Presentation Position & Direction Attribution (Random Baseline = 33.3%)",
        "",
        "| Regime | Task | Valid N | Hop1 Earliest (R0) | Hop1 Mid (R1) | Hop1 Latest (R2) | Hop1 p-val | Hop2 Earliest (R0) | Hop2 Latest (R2) | Hop2 p-val | Fwd Chain P(sel) | Bwd Chain P(sel) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in positional_table:
        md_lines.append(
            f"| {row['regime_id']} | {row['task_id']} | {row['n_valid']} | "
            f"{row['hop1_earliest_r0_pct']}% | {row['hop1_middle_r1_pct']}% | {row['hop1_latest_r2_pct']}% | "
            f"{row['hop1_pos_p']:.4f} | {row['hop2_earliest_r0_pct']}% | {row['hop2_latest_r2_pct']}% | "
            f"{row['hop2_pos_p']:.4f} | {row['fwd_chain_cond_prob']:.3f} | {row['bwd_chain_cond_prob']:.3f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Cross-Regime Attractor Consistency (Symbolic vs. Natural Language on Identical Graphs)",
            "",
            "| Comparison | Task | Both Valid N | Same-Path Agreement | Cohen's Kappa |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for row in cross_regime_consistency:
        md_lines.append(
            f"| {row['comparison']} | {row['task_id']} | {row['n_both_valid']} | "
            f"{row['same_path_agreement_pct']}% | {row['cohens_kappa']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Cross-Task Attractor Consistency (T1 1-Hop vs. T2 2-Hop on Identical Graphs)",
            "",
            "| Regime | Both Valid N | Same-Path Agreement | Cohen's Kappa |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for row in cross_task_consistency:
        md_lines.append(
            f"| {row['regime_id']} | {row['n_both_valid']} | "
            f"{row['t1_t2_same_path_pct']}% | {row['cohens_kappa']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Failure Taxonomy Breakdown (Across All 1,200 Trials)",
            "",
            "| Regime | Task | Errors | Distractor | Shortcut | Invalid Topo | Demo/OOV | Chimera | Format |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in error_breakdown_table:
        md_lines.append(
            f"| {row['regime_id']} | {row['task_id']} | {row['total_errors']} | "
            f"{row['distractor_capture']} | {row['shortcut_target']} | {row['invalid_topology_node']} | "
            f"{row['demo_leakage_or_oov']} | {row['cross_path_chimera']} | {row['format_error']} |"
        )

    report_md_path = out_dir / "attractor_summary_tables.md"
    report_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Log key highlights directly to console
    for row in positional_table:
        logger.info(
            stage="attribution",
            event="positional_attribution_row",
            message=(
                f"{row['regime_id']:24s} | {row['task_id']:9s} | "
                f"Hop1(R0/R1/R2)={row['hop1_earliest_r0_pct']:4.1f}/{row['hop1_middle_r1_pct']:4.1f}/{row['hop1_latest_r2_pct']:4.1f}% (p={row['hop1_pos_p']:.4f}) | "
                f"Hop2(R0/R2)={row['hop2_earliest_r0_pct']:4.1f}/{row['hop2_latest_r2_pct']:4.1f}% (p={row['hop2_pos_p']:.4f}) | "
                f"Fwd/Bwd={row['fwd_chain_cond_prob']:.2f}/{row['bwd_chain_cond_prob']:.2f}"
            ),
        )

    for row in cross_regime_consistency:
        logger.info(
            stage="attribution",
            event="cross_regime_consistency",
            message=(
                f"[Regime B vs C] {row['token_bucket']} | {row['task_id']:9s} | "
                f"agree={row['same_path_agreement_pct']:5.1f}% | kappa={row['cohens_kappa']:.4f}"
            ),
        )

    for row in cross_task_consistency:
        logger.info(
            stage="attribution",
            event="cross_task_consistency",
            message=(
                f"[Task T1 vs T2] {row['regime_id']:24s} | "
                f"agree={row['t1_t2_same_path_pct']:5.1f}% | kappa={row['cohens_kappa']:.4f}"
            ),
        )

    logger.register_artifacts([report_json_path, report_md_path])
    return logger.finalize(status="completed")


if __name__ == "__main__":
    run_attribution_analysis()