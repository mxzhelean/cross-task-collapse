"""
Canonical 8-edge 3-parallel-path DAG generator for attractor dynamics experiments.

Topology per graph instance (11 distinct nodes, 8 directed edges):
  - Root:        A
  - Bridges:     B1, B2, B3       (edges: A->B1, A->B2, A->B3)
  - Targets:     C1, C2, C3       (edges: B1->C1, B2->C2, B3->C3)
  - Distractors: D1, D2, D3, D4   (edges: D1->D2, D3->D4; disjoint to preserve path symmetry)

Generates canonical datasets under data/processed/:
  - graphs_nonce_1tok.jsonl
  - graphs_nonce_2tok.jsonl
  - graphs_entities_2tok.jsonl
  - graphs_entities_3tok.jsonl

Usage:
  python -m src.generator.graph_builder
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from src.utils.logger import init_logger

NODES_PER_GRAPH = 11
EDGES_PER_GRAPH = 8


def _assemble_single_dag(
    nodes: List[str],
    domain: str,
    vocab_type: str,
    token_bucket: str,
) -> Dict[str, Any]:
    """Build and verify a single canonical 8-edge DAG from 11 distinct node strings."""
    if len(nodes) != NODES_PER_GRAPH or len(set(nodes)) != NODES_PER_GRAPH:
        raise ValueError(f"Expected {NODES_PER_GRAPH} distinct nodes, got {len(set(nodes))}.")

    root = nodes[0]
    b1, b2, b3 = nodes[1], nodes[2], nodes[3]
    c1, c2, c3 = nodes[4], nodes[5], nodes[6]
    d1, d2, d3, d4 = nodes[7], nodes[8], nodes[9], nodes[10]

    canonical_edges: List[Tuple[str, str]] = [
        (root, b1),
        (root, b2),
        (root, b3),
        (b1, c1),
        (b2, c2),
        (b3, c3),
        (d1, d2),
        (d3, d4),
    ]

    if len(canonical_edges) != EDGES_PER_GRAPH or len(set(canonical_edges)) != EDGES_PER_GRAPH:
        raise AssertionError("Canonical DAG edge count invariant violated.")

    paths = [
        {"path_id": "P1", "root": root, "bridge": b1, "target": c1},
        {"path_id": "P2", "root": root, "bridge": b2, "target": c2},
        {"path_id": "P3", "root": root, "bridge": b3, "target": c3},
    ]

    return {
        "domain": domain,
        "vocab_type": vocab_type,
        "token_bucket": token_bucket,
        "nodes": {
            "root": root,
            "bridges": [b1, b2, b3],
            "targets": [c1, c2, c3],
            "distractors": [d1, d2, d3, d4],
            "all": list(nodes),
        },
        "canonical_edges": [[u, v] for u, v in canonical_edges],
        "paths": paths,
        "valid_targets": [c1, c2, c3],
    }


def build_nonce_trials(
    words: List[str],
    bucket_label: str,
    num_trials: int,
    num_few_shot: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Sample trials for Regime A (nonce words) with zero intra-trial lexical overlap."""
    graphs_per_trial = num_few_shot + 1
    nodes_needed = graphs_per_trial * NODES_PER_GRAPH
    if len(words) < nodes_needed:
        raise ValueError(
            f"Nonce pool ({len(words)}) smaller than nodes needed per trial ({nodes_needed})."
        )

    rng = random.Random(seed)
    trials: List[Dict[str, Any]] = []

    for trial_idx in range(num_trials):
        sampled = rng.sample(words, nodes_needed)
        # Verify strict disjointness across all demos + test graph
        assert len(set(sampled)) == nodes_needed

        demo_graphs = []
        for k in range(num_few_shot):
            chunk = sampled[k * NODES_PER_GRAPH : (k + 1) * NODES_PER_GRAPH]
            demo_graphs.append(
                _assemble_single_dag(
                    nodes=chunk,
                    domain="nonce_synthetic",
                    vocab_type="nonce",
                    token_bucket=bucket_label,
                )
            )

        test_chunk = sampled[num_few_shot * NODES_PER_GRAPH : nodes_needed]
        test_graph = _assemble_single_dag(
            nodes=test_chunk,
            domain="nonce_synthetic",
            vocab_type="nonce",
            token_bucket=bucket_label,
        )

        trials.append(
            {
                "trial_id": f"nonce_{bucket_label}_{trial_idx:04d}",
                "trial_index": trial_idx,
                "vocab_type": "nonce",
                "token_bucket": bucket_label,
                "num_few_shot": num_few_shot,
                "few_shot_graphs": demo_graphs,
                "test_graph": test_graph,
            }
        )

    return trials


def build_entity_trials(
    domains_map: Dict[str, Dict[str, List[str]]],
    bucket_key: str,
    num_trials: int,
    num_few_shot: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """
    Sample trials for Regime B/C using domain-isolated real entities.
    Each graph in a trial draws all 11 nodes from its own distinct academic domain.
    """
    graphs_per_trial = num_few_shot + 1
    eligible_domains: List[str] = []
    skipped_domains: List[str] = []

    for domain, buckets in sorted(domains_map.items()):
        pool = buckets.get(bucket_key, [])
        if len(pool) >= NODES_PER_GRAPH:
            eligible_domains.append(domain)
        else:
            skipped_domains.append(f"{domain}({len(pool)})")

    if len(eligible_domains) < graphs_per_trial:
        raise ValueError(
            f"Bucket '{bucket_key}' only has {len(eligible_domains)} domains with >= {NODES_PER_GRAPH} entities; "
            f"need at least {graphs_per_trial} distinct domains."
        )

    rng = random.Random(seed)
    trials: List[Dict[str, Any]] = []

    for trial_idx in range(num_trials):
        chosen_domains = rng.sample(eligible_domains, graphs_per_trial)
        all_trial_nodes: List[str] = []

        demo_graphs = []
        for k in range(num_few_shot):
            dom = chosen_domains[k]
            ent_pool = domains_map[dom][bucket_key]
            chunk = rng.sample(ent_pool, NODES_PER_GRAPH)
            all_trial_nodes.extend(chunk)
            demo_graphs.append(
                _assemble_single_dag(
                    nodes=chunk,
                    domain=dom,
                    vocab_type="aligned_entity",
                    token_bucket=bucket_key,
                )
            )

        test_dom = chosen_domains[num_few_shot]
        test_chunk = rng.sample(domains_map[test_dom][bucket_key], NODES_PER_GRAPH)
        all_trial_nodes.extend(test_chunk)
        test_graph = _assemble_single_dag(
            nodes=test_chunk,
            domain=test_dom,
            vocab_type="aligned_entity",
            token_bucket=bucket_key,
        )

        # Verify strict zero-overlap across all 44 entities in this trial
        assert len(set(all_trial_nodes)) == graphs_per_trial * NODES_PER_GRAPH

        trials.append(
            {
                "trial_id": f"entity_{bucket_key}_{trial_idx:04d}",
                "trial_index": trial_idx,
                "vocab_type": "aligned_entity",
                "token_bucket": bucket_key,
                "num_few_shot": num_few_shot,
                "domains_used": chosen_domains,
                "few_shot_graphs": demo_graphs,
                "test_graph": test_graph,
            }
        )

    return trials, eligible_domains, skipped_domains


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_graph_builder(
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
) -> Dict[str, Any]:
    with Path(exp_cfg_path).open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    exp_id = exp_cfg["experiment_meta"]["exp_id"]
    base_seed = int(exp_cfg["experiment_meta"]["seed"])

    logger = init_logger(
        exp_id=f"{exp_id}_graph_builder",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[exp_cfg_path, runtime_cfg_path],
    )

    # Support flexible config placement while guaranteeing clean defaults
    g_cfg = exp_cfg.get("graph_builder", exp_cfg.get("dataset", {}))
    num_trials = int(g_cfg.get("num_trials", g_cfg.get("num_samples", 100)))
    num_few_shot = int(g_cfg.get("num_few_shot", 3))
    out_dir = Path(g_cfg.get("output_dir", "data/processed"))

    vocab_cfg = exp_cfg["vocab_audit"]
    with Path(vocab_cfg["nonce_1tok_file"]).open("r", encoding="utf-8") as f:
        nonce_1tok = json.load(f)["words"]
    with Path(vocab_cfg["nonce_2tok_file"]).open("r", encoding="utf-8") as f:
        nonce_2tok = json.load(f)["words"]
    with Path(vocab_cfg["entities_aligned_file"]).open("r", encoding="utf-8") as f:
        entities_data = json.load(f)["domains"]

    artifacts: List[Path] = []
    created_at = datetime.now(timezone.utc).isoformat()

    # 1. Build Nonce Datasets (1-tok & 2-tok)
    for offset, (b_label, word_pool) in enumerate([("1_tok", nonce_1tok), ("2_tok", nonce_2tok)]):
        trials = build_nonce_trials(
            words=word_pool,
            bucket_label=b_label,
            num_trials=num_trials,
            num_few_shot=num_few_shot,
            seed=base_seed + 100 + offset,
        )
        out_path = out_dir / f"graphs_nonce_{b_label.replace('_', '')}.jsonl"
        _write_jsonl(out_path, trials)
        artifacts.append(out_path)
        logger.info(
            stage="graph_builder",
            event="nonce_graphs_built",
            message=f"Built {len(trials)} trials ({num_few_shot}-shot + test) -> {out_path}",
            data={"bucket": b_label, "trials": len(trials), "pool_size": len(word_pool)},
        )

    # 2. Build Domain-Aligned Entity Datasets (2-tok & 3-tok)
    for offset, b_key in enumerate(["2_tok", "3_tok"]):
        trials, eligible, skipped = build_entity_trials(
            domains_map=entities_data,
            bucket_key=b_key,
            num_trials=num_trials,
            num_few_shot=num_few_shot,
            seed=base_seed + 200 + offset,
        )
        out_path = out_dir / f"graphs_entities_{b_key.replace('_', '')}.jsonl"
        _write_jsonl(out_path, trials)
        artifacts.append(out_path)
        logger.info(
            stage="graph_builder",
            event="entity_graphs_built",
            message=(
                f"Built {len(trials)} trials -> {out_path} | "
                f"eligible_domains={len(eligible)} {eligible}, skipped={skipped}"
            ),
            data={
                "bucket": b_key,
                "trials": len(trials),
                "eligible_domains": eligible,
                "skipped_domains": skipped,
                "created_at_utc": created_at,
            },
        )

    logger.register_artifacts(artifacts)
    return logger.finalize(status="completed")


if __name__ == "__main__":
    run_graph_builder()