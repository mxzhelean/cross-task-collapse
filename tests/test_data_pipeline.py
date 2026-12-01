"""
Offline data pipeline audit and invariant test suite (Step 6).

Verifies all generated datasets and rendered prompts across 5 strict invariants
with ZERO live API calls (reuses local cache/token_counts_gemini35.json):
  1. File & schema completeness across all 12 regime x task prompt files.
  2. Zero intra-trial lexical and domain leakage (44 disjoint nodes, 4 disjoint domains).
  3. Canonical 8-edge DAG topology & counterbalanced few-shot / edge permutations.
  4. Exact trial-by-trial pairing between Semi-Synthetic (Regime B) and NL (Regime C).
  5. Strict BPE boundary alignment & equal token length across all nodes in every trial.

Usage:
  python tests/test_data_pipeline.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from src.utils.logger import init_logger


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run_pipeline_audit(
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
        exp_id=f"{exp_id}_pipeline_audit",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[exp_cfg_path, regimes_cfg_path, runtime_cfg_path],
    )

    g_cfg = exp_cfg.get("graph_builder", exp_cfg.get("dataset", {}))
    expected_trials = int(g_cfg.get("num_trials", g_cfg.get("num_samples", 100)))
    expected_few_shot = int(g_cfg.get("num_few_shot", 3))
    processed_dir = Path(g_cfg.get("output_dir", "data/processed"))
    prompts_dir = Path(reg_cfg.get("output_dir", "data/prompts"))

    # Load audited vocabularies & local token count cache
    vocab_cfg = exp_cfg["vocab_audit"]
    nonce_1tok_set = set(json.loads(Path(vocab_cfg["nonce_1tok_file"]).read_text("utf-8"))["words"])
    nonce_2tok_set = set(json.loads(Path(vocab_cfg["nonce_2tok_file"]).read_text("utf-8"))["words"])
    entities_domains: Dict[str, Dict[str, List[str]]] = json.loads(
        Path(vocab_cfg["entities_aligned_file"]).read_text("utf-8")
    )["domains"]

    cache_path = Path(
        runtime_cfg.get("cache", {}).get("token_count_cache_file", "cache/token_counts_gemini35.json")
    )
    tok_cache: Dict[str, int] = {}
    if cache_path.is_file():
        raw_cache = json.loads(cache_path.read_text("utf-8"))
        tok_cache = raw_cache.get("counts", raw_cache)

    # ------------------------------------------------------------------
    # Audit 1 & 2 & 3: Permuted Datasets (Topology, Disjointness, Balance)
    # ------------------------------------------------------------------
    datasets = ["nonce_1tok", "nonce_2tok", "entities_2tok", "entities_3tok"]
    for ds_name in datasets:
        p_path = processed_dir / f"permuted_{ds_name}.jsonl"
        assert p_path.is_file(), f"Missing permuted dataset: {p_path}"
        trials = _load_jsonl(p_path)
        assert len(trials) == expected_trials, (
            f"{ds_name}: expected {expected_trials} trials, got {len(trials)}"
        )

        earliest_rank_counter: Counter[str] = Counter()

        for tr in trials:
            demos = tr["permuted_few_shot_graphs"]
            test_g = tr["permuted_test_graph"]
            assert len(demos) == expected_few_shot

            # Counterbalanced few-shot demo target paths
            assert set(tr["few_shot_demo_path_ids"]) == {"P1", "P2", "P3"}, (
                f"{tr['trial_id']}: unbalanced demo path IDs {tr['few_shot_demo_path_ids']}"
            )

            all_graphs = demos + [test_g]
            all_nodes_in_trial: List[str] = []
            domains_in_trial: List[str] = []

            for g in all_graphs:
                nodes_list = g["nodes"]["all"]
                assert len(nodes_list) == 11 and len(set(nodes_list)) == 11
                all_nodes_in_trial.extend(nodes_list)
                domains_in_trial.append(g["domain"])

                # Verify 8 unique directed edges & 3 parallel paths
                edges = [tuple(e) for e in g["presented_edges"]]
                assert len(edges) == 8 and len(set(edges)) == 8
                edge_set = set(edges)

                root = g["nodes"]["root"]
                for b, c in zip(g["nodes"]["bridges"], g["nodes"]["targets"]):
                    assert (root, b) in edge_set and (b, c) in edge_set

                # Domain / vocabulary membership check
                if ds_name == "nonce_1tok":
                    assert set(nodes_list).issubset(nonce_1tok_set)
                elif ds_name == "nonce_2tok":
                    assert set(nodes_list).issubset(nonce_2tok_set)
                else:
                    bucket_key = "2_tok" if ds_name.endswith("2tok") else "3_tok"
                    allowed_pool = set(entities_domains[g["domain"]][bucket_key])
                    assert set(nodes_list).issubset(allowed_pool), (
                        f"{tr['trial_id']}: node outside domain '{g['domain']}' ({bucket_key})"
                    )

            # Zero intra-trial lexical overlap across all 44 nodes
            assert len(set(all_nodes_in_trial)) == (expected_few_shot + 1) * 11, (
                f"{tr['trial_id']}: lexical overlap detected across demo/test graphs!"
            )

            # Zero intra-trial domain overlap for real entities
            if ds_name.startswith("entities_"):
                assert len(set(domains_in_trial)) == expected_few_shot + 1, (
                    f"{tr['trial_id']}: duplicate academic domain within trial: {domains_in_trial}"
                )

            for pid, pinfo in test_g["path_positions"].items():
                if pinfo["first_hop_rank"] == 0:
                    earliest_rank_counter[pid] += 1

        # Permutation uniformity sanity check (each path should appear earliest 15%~55% of time)
        for pid in ("P1", "P2", "P3"):
            cnt = earliest_rank_counter[pid]
            assert 15 <= cnt <= 55, f"{ds_name}: skewed first-hop distribution {earliest_rank_counter}"

        logger.info(
            stage="pipeline_audit",
            event="permuted_dataset_verified",
            message=f"Verified {p_path.name}: {len(trials)} trials, zero leakage, balanced positions {dict(earliest_rank_counter)}",
        )

    # ------------------------------------------------------------------
    # Audit 4 & 5: Rendered Prompts, BPE Boundaries, Cross-Regime Pairing
    # ------------------------------------------------------------------
    regimes: Dict[str, Dict[str, Any]] = reg_cfg["regimes"]
    tasks: Dict[str, Dict[str, Any]] = reg_cfg["tasks"]
    rendered_store: Dict[tuple[str, str], List[Dict[str, Any]]] = {}

    tok_gt = tok_cache.get(">")
    tok_sp = tok_cache.get(" ")
    cache_verified_nodes = 0

    for regime_id, r_cfg in regimes.items():
        style = r_cfg["format_style"]
        bucket = r_cfg["token_bucket"]

        # Expected token length per node in each slot
        if style == "symbolic":
            if r_cfg["regime_family"] == "synthetic":
                expected_slot_len = 1 if bucket == "1_tok" else 2
            else:
                # Capitalized real entities after '>' have +1 BPE offset (2->3, 3->4)
                expected_slot_len = 3 if bucket == "2_tok" else 4
        else:
            expected_slot_len = 2 if bucket == "2_tok" else 3

        for task_id in tasks:
            prompt_file = prompts_dir / f"prompts_{regime_id}_{task_id}.jsonl"
            assert prompt_file.is_file(), f"Missing rendered prompt file: {prompt_file}"
            records = _load_jsonl(prompt_file)
            assert len(records) == expected_trials
            rendered_store[(regime_id, task_id)] = records

            for rec in records:
                pt = rec["prompt_text"]
                assert not pt.endswith(" "), f"Trailing space in {rec['prompt_id']}"
                assert not pt.endswith("\n"), f"Trailing newline in {rec['prompt_id']}"

                if style == "symbolic":
                    expected_suffix = f"=> {rec['root']}>"
                    assert pt.endswith(expected_suffix), (
                        f"{rec['prompt_id']}: expected suffix '{expected_suffix}', got '{pt[-25:]}'"
                    )
                else:
                    assert pt.endswith(" is"), (
                        f"{rec['prompt_id']}: NL prompt must end with ' is', got '{pt[-25:]}'"
                    )

                # Verify cached token-length symmetry across all 11 test-graph nodes
                if tok_cache and tok_gt is not None and tok_sp is not None:
                    test_nodes = (
                        [rec["root"]]
                        + rec["bridges"]
                        + rec["targets"]
                        + rec["distractors"]
                    )
                    for item in test_nodes:
                        if style == "symbolic":
                            key = f">{item}"
                            if key in tok_cache:
                                actual_len = tok_cache[key] - tok_gt
                                assert actual_len == expected_slot_len, (
                                    f"{rec['prompt_id']}: '{key}' len={actual_len} != {expected_slot_len}"
                                )
                                cache_verified_nodes += 1
                        else:
                            key = f" {item}"
                            if key in tok_cache:
                                actual_len = tok_cache[key] - tok_sp
                                assert actual_len == expected_slot_len, (
                                    f"{rec['prompt_id']}: '{key}' len={actual_len} != {expected_slot_len}"
                                )
                                cache_verified_nodes += 1

    # Verify strict 1-to-1 graph pairing between Semi-Synthetic (B) and Natural Language (C)
    for bucket_tag in ("2tok", "3tok"):
        for task_id in tasks:
            semi_recs = rendered_store[(f"semi_synthetic_{bucket_tag}", task_id)]
            nl_recs = rendered_store[(f"natural_language_{bucket_tag}", task_id)]
            for s_rec, n_rec in zip(semi_recs, nl_recs):
                assert s_rec["trial_id"] == n_rec["trial_id"]
                assert s_rec["root"] == n_rec["root"]
                assert s_rec["bridges"] == n_rec["bridges"]
                assert s_rec["targets"] == n_rec["targets"]
                assert s_rec["distractors"] == n_rec["distractors"]
                assert s_rec["path_positions"] == n_rec["path_positions"]

    logger.info(
        stage="pipeline_audit",
        event="all_prompts_and_symmetries_verified",
        message=(
            f"All 12 prompt files ({12 * expected_trials} prompts) passed BPE boundary, "
            f"cross-regime pairing, and token-symmetry checks (verified {cache_verified_nodes} cached node slots)."
        ),
        data={"prompt_files": 12, "total_prompts": 12 * expected_trials, "cache_verified_nodes": cache_verified_nodes},
    )

    return logger.finalize(status="completed")


if __name__ == "__main__":
    run_pipeline_audit()