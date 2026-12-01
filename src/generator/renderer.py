"""
Prompt renderer across Symbolic (Regime A/B) and Natural Language (Regime C) formats
for Task T1 (1-hop bridge selection) and Task T2 (2-hop path completion).

Guarantees strict BPE boundary alignment:
  - Symbolic prompts end at `=> A>` (no trailing whitespace) so the 1st generated token
    enters the exact audited `>Item` slot.
  - Natural language prompts end at `... is` (no trailing whitespace) so the 1st generated
    token enters the exact audited ` Entity` slot with SentencePiece leading space.

Reads permuted datasets from data/processed/permuted_*.jsonl and writes:
  - data/prompts/prompts_<regime_id>_<task_id>.jsonl (12 files, 100 trials each)

Usage:
  python -m src.generator.renderer
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from src.utils.logger import init_logger


def _render_symbolic_example(
    graph: Dict[str, Any],
    task_id: str,
    r_cfg: Dict[str, Any],
    is_query: bool,
) -> str:
    arrow = r_cfg["arrow"]
    edge_sep = r_cfg["edge_sep"]
    g_open = r_cfg["graph_open"]
    g_close = r_cfg["graph_close"]
    q_arrow = r_cfg["query_arrow"]

    edges_str = edge_sep.join(f"{u}{arrow}{v}" for u, v in graph["presented_edges"])
    root = graph["nodes"]["root"]
    prefix = f"{g_open}{edges_str}{g_close}{q_arrow}{root}{arrow}"

    if is_query:
        return prefix

    demo = graph["demo_answer"]
    if demo is None:
        raise ValueError("Few-shot demo graph missing 'demo_answer'.")

    if task_id == "T1_bridge":
        return f"{prefix}{demo['bridge']}"
    elif task_id == "T2_path":
        return f"{prefix}{demo['bridge']}{arrow}{demo['target']}"
    else:
        raise ValueError(f"Unsupported task_id: {task_id}")


def _render_nl_example(
    graph: Dict[str, Any],
    task_id: str,
    is_query: bool,
) -> str:
    edges_str = ", ".join(f"{u} leads to {v}" for u, v in graph["presented_edges"])
    root = graph["nodes"]["root"]

    if task_id == "T1_bridge":
        stem = f"Connections: {edges_str}. From {root}, the next step is"
        if is_query:
            return stem
        demo = graph["demo_answer"]
        return f"{stem} {demo['bridge']}."
    elif task_id == "T2_path":
        stem = f"Connections: {edges_str}. From {root}, the full path is"
        if is_query:
            return stem
        demo = graph["demo_answer"]
        return f"{stem} {demo['bridge']}, then {demo['target']}."
    else:
        raise ValueError(f"Unsupported task_id: {task_id}")


def render_trial_prompt(
    trial: Dict[str, Any],
    regime_id: str,
    r_cfg: Dict[str, Any],
    task_id: str,
    t_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Render a single trial into a complete few-shot prompt record with ground-truth metadata."""
    style = r_cfg["format_style"]
    lines: List[str] = []

    if style == "symbolic":
        lines.append(t_cfg["symbolic_instruction"])
        for demo_g in trial["permuted_few_shot_graphs"]:
            lines.append(_render_symbolic_example(demo_g, task_id, r_cfg, is_query=False))
        lines.append(_render_symbolic_example(trial["permuted_test_graph"], task_id, r_cfg, is_query=True))
    elif style == "natural_language":
        lines.append(t_cfg["nl_instruction"])
        for demo_g in trial["permuted_few_shot_graphs"]:
            lines.append(_render_nl_example(demo_g, task_id, is_query=False))
        lines.append(_render_nl_example(trial["permuted_test_graph"], task_id, is_query=True))
    else:
        raise ValueError(f"Unknown format_style: {style}")

    prompt_text = "\n".join(lines)
    if prompt_text.endswith(" "):
        raise AssertionError(f"Trailing whitespace detected in prompt for {trial['trial_id']}")

    test_g = trial["permuted_test_graph"]
    nodes = test_g["nodes"]

    return {
        "prompt_id": f"{regime_id}__{task_id}__{trial['trial_id']}",
        "regime_id": regime_id,
        "regime_family": r_cfg["regime_family"],
        "format_style": style,
        "token_bucket": r_cfg["token_bucket"],
        "task_id": task_id,
        "trial_id": trial["trial_id"],
        "trial_index": trial["trial_index"],
        "test_domain": test_g["domain"],
        "prompt_text": prompt_text,
        "root": nodes["root"],
        "bridges": nodes["bridges"],
        "targets": nodes["targets"],
        "distractors": nodes["distractors"],
        "valid_targets": test_g["valid_targets"],
        "path_positions": test_g["path_positions"],
        "few_shot_demo_path_ids": trial["few_shot_demo_path_ids"],
    }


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


def run_renderer(
    regimes_cfg_path: str | Path = "configs/regimes.yaml",
    exp_cfg_path: str | Path = "configs/experiments.yaml",
    runtime_cfg_path: str | Path = "configs/runtime.yaml",
) -> Dict[str, Any]:
    with Path(regimes_cfg_path).open("r", encoding="utf-8") as f:
        reg_cfg = yaml.safe_load(f)
    with Path(exp_cfg_path).open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    exp_id = exp_cfg["experiment_meta"]["exp_id"]
    logger = init_logger(
        exp_id=f"{exp_id}_renderer",
        runtime_cfg_path=runtime_cfg_path,
        config_paths=[regimes_cfg_path, exp_cfg_path, runtime_cfg_path],
    )

    g_cfg = exp_cfg.get("graph_builder", exp_cfg.get("dataset", {}))
    processed_dir = Path(g_cfg.get("output_dir", "data/processed"))
    prompts_dir = Path(reg_cfg.get("output_dir", "data/prompts"))

    tasks: Dict[str, Dict[str, Any]] = reg_cfg["tasks"]
    regimes: Dict[str, Dict[str, Any]] = reg_cfg["regimes"]

    # Cache loaded permuted datasets in memory
    dataset_cache: Dict[str, List[Dict[str, Any]]] = {}
    artifacts: List[Path] = []

    for regime_id, r_cfg in regimes.items():
        ds_name = r_cfg["source_dataset"]
        if ds_name not in dataset_cache:
            ds_path = processed_dir / f"permuted_{ds_name}.jsonl"
            if not ds_path.is_file():
                logger.error(
                    stage="renderer",
                    event="missing_permuted_dataset",
                    message=f"Permuted dataset not found: {ds_path}",
                )
                logger.finalize(status="failed")
                raise FileNotFoundError(f"Missing permuted dataset: {ds_path}")
            dataset_cache[ds_name] = _read_jsonl(ds_path)

        trials = dataset_cache[ds_name]
        for task_id, t_cfg in tasks.items():
            rendered = [
                render_trial_prompt(
                    trial=tr,
                    regime_id=regime_id,
                    r_cfg=r_cfg,
                    task_id=task_id,
                    t_cfg=t_cfg,
                )
                for tr in trials
            ]
            out_path = prompts_dir / f"prompts_{regime_id}_{task_id}.jsonl"
            _write_jsonl(out_path, rendered)
            artifacts.append(out_path)

            avg_chars = sum(len(x["prompt_text"]) for x in rendered) / max(1, len(rendered))
            logger.info(
                stage="renderer",
                event="prompts_rendered",
                message=f"Rendered {len(rendered)} prompts -> {out_path} (avg_chars={avg_chars:.1f})",
                data={
                    "regime_id": regime_id,
                    "task_id": task_id,
                    "count": len(rendered),
                    "avg_chars": round(avg_chars, 1),
                    "sample_tail": rendered[0]["prompt_text"].splitlines()[-1],
                },
            )

    logger.register_artifacts(artifacts)
    return logger.finalize(status="completed")


if __name__ == "__main__":
    run_renderer()