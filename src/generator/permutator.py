"""
Edge-order permutator and positional bias counterbalancer for 8-edge DAG trials.

Eliminates primacy/recency and syntactic-distance confounders by:
  1. Deterministically shuffling the 8 directed edges within every demo and test graph.
  2. Counterbalancing demonstrated target paths (P1, P2, P3) across the 3 few-shot examples.
  3. Recording exact 0-based edge positions and presentation ranks for downstream attribution.

Reads canonical datasets from data/processed/graphs_*.jsonl and writes:
  - data/processed/permuted_nonce_1tok.jsonl
  - data/processed/permuted_nonce_2tok.jsonl
  - data/processed/permuted_entities_2tok.jsonl
  - data/processed/permuted_entities_3tok.jsonl

Usage:
  python -m src.generator.permutator
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.utils.logger import init_logger

DATASET_OFFSETS: Dict[str, int] = {
    "nonce_1tok": 1000,
    "nonce_2tok": 2000,
    "entities_2tok": 3000,
    "entities_3tok": 4000,
}


def permute_single_graph(
    graph: Dict[str, Any],
    rng: random.Random,
    demo_target_path_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Shuffle the 8 canonical edges of a single DAG and compute positional metadata
    for each of the 3 parallel paths (P1, P2, P3).
    """
    canonical_edges: List[List[str]] = graph["canonical_edges"]
    presented_edges: List[List[str]] = [list(edge) for edge in canonical_edges]
    rng.shuffle(presented_edges)

    edge_pos_lookup: Dict[tuple[str, str], int] = {
        (u, v): idx for idx, (u, v) in enumerate(presented_edges)
    }

    path_positions: Dict[str, Dict[str, Any]] = {}
    for p in graph["paths"]:
        pid = p["path_id"]
        root = p["root"]
        bridge = p["bridge"]
        target = p["target"]

        hop1_pos = edge_pos_lookup[(root, bridge)]
        hop2_pos = edge_pos_lookup[(bridge, target)]
        path_positions[pid] = {
            "path_id": pid,
            "root": root,
            "bridge": bridge,
            "target": target,
            "hop1_pos": hop1_pos,
            "hop2_pos": hop2_pos,
            "hop_distance": hop2_pos - hop1_pos,
            "mean_pos": (hop1_pos + hop2_pos) / 2.0,
        }

    # Compute presentation order ranks (0 = seen earliest in edge list, 2 = seen latest)
    by_hop1 = sorted(path_positions.values(), key=lambda x: x["hop1_pos"])
    for rank, item in enumerate(by_hop1):
        path_positions[item["path_id"]]["first_hop_rank"] = rank

    by_hop2 = sorted(path_positions.values(), key=lambda x: x["hop2_pos"])
    for rank, item in enumerate(by_hop2):
        path_positions[item["path_id"]]["second_hop_rank"] = rank

    demo_answer: Optional[Dict[str, Any]] = None
    if demo_target_path_id is not None:
        chosen = path_positions[demo_target_path_id]
        demo_answer = {
            "path_id": demo_target_path_id,
            "root": chosen["root"],
            "bridge": chosen["bridge"],
            "target": chosen["target"],
            "hop_chain": [chosen["root"], chosen["bridge"], chosen["target"]],
        }

    return {
        "domain": graph["domain"],
        "vocab_type": graph["vocab_type"],
        "token_bucket": graph["token_bucket"],
        "nodes": graph["nodes"],
        "presented_edges": presented_edges,
        "path_positions": path_positions,
        "valid_targets": graph["valid_targets"],
        "demo_answer": demo_answer,
    }


def permute_trial(
    trial: Dict[str, Any],
    base_seed: int,
    dataset_offset: int,
) -> Dict[str, Any]:
    """
    Deterministically permute all few-shot demos and the test graph in a trial,
    enforcing balanced P1/P2/P3 target demonstrations across few-shot examples.
    """
    trial_idx = int(trial["trial_index"])
    trial_seed = base_seed + dataset_offset + trial_idx
    rng = random.Random(trial_seed)

    few_shot_graphs: List[Dict[str, Any]] = trial["few_shot_graphs"]
    num_demos = len(few_shot_graphs)

    # Counterbalance demonstrated path IDs across few-shot examples (e.g., [P1, P2, P3] shuffled)
    base_path_ids = [p["path_id"] for p in few_shot_graphs[0]["paths"]]
    demo_target_ids = [base_path_ids[i % len(base_path_ids)] for i in range(num_demos)]
    rng.shuffle(demo_target_ids)

    permuted_demos: List[Dict[str, Any]] = []
    for demo_graph, target_pid in zip(few_shot_graphs, demo_target_ids):
        permuted_demos.append(
            permute_single_graph(
                graph=demo_graph,
                rng=rng,
                demo_target_path_id=target_pid,
            )
        )

    permuted_test = permute_single_graph(
        graph=trial["test_graph"],
        rng=rng,
        demo_target_path_id=None,
    )

    out = dict(trial)
    out["permutation_seed"] = trial_seed
    out["few_shot_demo_path_ids"] = demo_target_ids
    out["permuted_few_shot_graphs"] = permuted_demos
    out["permuted_test_graph"] = permuted_test
    return out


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


def run_permutator(
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
) -> Dict[str, Any]:
    with Path(exp_cfg_path).open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    exp_id = exp_cfg["experiment_meta"]["exp_id"]
    base_seed = int(exp_cfg["experiment_meta"]["seed"])

    logger = init_logger(
        exp_id=f"{exp_id}_permutator",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[exp_cfg_path, runtime_cfg_path],
    )

    g_cfg = exp_cfg.get("graph_builder", exp_cfg.get("dataset", {}))
    data_dir = Path(g_cfg.get("output_dir", "data/processed"))

    artifacts: List[Path] = []

    for ds_name, offset in DATASET_OFFSETS.items():
        in_path = data_dir / f"graphs_{ds_name}.jsonl"
        if not in_path.is_file():
            logger.error(
                stage="permutator",
                event="missing_input_dataset",
                message=f"Expected canonical graph file not found: {in_path}",
            )
            logger.finalize(status="failed")
            raise FileNotFoundError(f"Missing canonical graph file: {in_path}")

        raw_trials = _read_jsonl(in_path)
        permuted_trials = [
            permute_trial(trial=t, base_seed=base_seed, dataset_offset=offset)
            for t in raw_trials
        ]

        # Audit positional balance on test_graph first_hop_rank == 0
        earliest_counts = {"P1": 0, "P2": 0, "P3": 0}
        for pt in permuted_trials:
            for pid, pinfo in pt["permuted_test_graph"]["path_positions"].items():
                if pinfo["first_hop_rank"] == 0:
                    earliest_counts[pid] += 1

        out_path = data_dir / f"permuted_{ds_name}.jsonl"
        _write_jsonl(out_path, permuted_trials)
        artifacts.append(out_path)

        logger.info(
            stage="permutator",
            event="dataset_permuted",
            message=(
                f"Permuted {len(permuted_trials)} trials -> {out_path} | "
                f"test_earliest_hop1_dist={earliest_counts}"
            ),
            data={
                "dataset": ds_name,
                "num_trials": len(permuted_trials),
                "test_earliest_hop1_dist": earliest_counts,
            },
        )

    logger.register_artifacts(artifacts)
    return logger.finalize(status="completed")


if __name__ == "__main__":
    run_permutator()