"""Deterministic benchmark summaries with case-level paired uncertainty."""

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.contracts import (
    RunResult,
    load_jsonl,
    make_manifest,
    sha256_file,
)
from evaluation.scoring import aggregate


PAIR_METRICS: Tuple[str, ...] = (
    "task_success",
    "assertion_score",
    "top8_tool_recall",
    "tool_execution_recall",
    "source_resolution_rate",
    "factual_claim_linkage_rate",
    "arguments_valid",
    "wall_seconds",
    "tokens",
    "cost_usd",
)
AGENT_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("direct_llm", "react_tools_all"),
    ("react_tools_all", "react_tools_routed"),
    ("react_tools_routed", "react_routed_skill"),
)
CAMPAIGN_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("campaign_critic_disabled", "campaign_critic_enabled"),
)


def _metric(row: Dict[str, Any], key: str) -> Optional[float]:
    if key == "wall_seconds":
        value = row.get("wall_seconds")
    else:
        metrics = row.get("metrics") or {}
        value = metrics.get(key)
    if value is None or isinstance(value, str):
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        observed = float(value)
    except (TypeError, ValueError):
        return None
    return observed if math.isfinite(observed) else None


def _mean(values: Iterable[float]) -> Optional[float]:
    observed = list(values)
    return sum(observed) / len(observed) if observed else None


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _stable_seed(seed: int, *parts: str) -> int:
    value = str(seed) + ":" + ":".join(parts)
    result = 0
    for byte in value.encode("utf-8"):
        result = ((result * 131) + byte) % (2 ** 32)
    return result


def _case_variant_values(
    rows: Sequence[Dict[str, Any]],
    metric: str,
) -> Dict[Tuple[str, str], float]:
    grouped: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in rows:
        value = _metric(row, metric)
        if value is None:
            continue
        grouped[(str(row["case_id"]), str(row["variant"]))].append(value)
    return {
        key: float(_mean(values))
        for key, values in grouped.items()
    }


def _paired_metric(
    rows: Sequence[Dict[str, Any]],
    left_variant: str,
    right_variant: str,
    metric: str,
    *,
    bootstrap_seed: int,
    bootstrap_samples: int,
) -> Optional[Dict[str, Any]]:
    values = _case_variant_values(rows, metric)
    case_ids = sorted({
        case_id
        for case_id, variant in values
        if variant == left_variant
        and (case_id, right_variant) in values
    })
    if not case_ids:
        return None
    left = [values[(case_id, left_variant)] for case_id in case_ids]
    right = [values[(case_id, right_variant)] for case_id in case_ids]
    differences = [
        right_value - left_value
        for left_value, right_value in zip(left, right)
    ]
    rng = random.Random(
        _stable_seed(
            bootstrap_seed,
            left_variant,
            right_variant,
            metric,
        )
    )
    bootstrap = []
    for _ in range(bootstrap_samples):
        sample = [
            differences[rng.randrange(len(differences))]
            for _ in differences
        ]
        bootstrap.append(float(_mean(sample)))
    return {
        "unit": "case",
        "paired_cases": len(case_ids),
        "left_mean": _mean(left),
        "right_mean": _mean(right),
        "difference_right_minus_left": _mean(differences),
        "ci95": [
            _percentile(bootstrap, 0.025),
            _percentile(bootstrap, 0.975),
        ],
    }


def _comparison_summary(
    rows: Sequence[Dict[str, Any]],
    left_variant: str,
    right_variant: str,
    *,
    bootstrap_seed: int,
    bootstrap_samples: int,
) -> Dict[str, Any]:
    metrics = {}
    for metric in PAIR_METRICS:
        summary = _paired_metric(
            rows,
            left_variant,
            right_variant,
            metric,
            bootstrap_seed=bootstrap_seed,
            bootstrap_samples=bootstrap_samples,
        )
        if summary is not None:
            metrics[metric] = summary
    return {
        "left_variant": left_variant,
        "right_variant": right_variant,
        "difference_direction": "right_minus_left",
        "metrics": metrics,
    }


def _group_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_variant[str(row.get("variant") or "unknown")].append(row)
    return {
        "overall": aggregate(rows),
        "by_variant": {
            variant: aggregate(items)
            for variant, items in sorted(by_variant.items())
        },
    }


def build_summary(
    rows: Sequence[Dict[str, Any]],
    *,
    bootstrap_seed: int = 2026,
    bootstrap_samples: int = 10000,
) -> Dict[str, Any]:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if not rows:
        raise ValueError("No benchmark result rows are available to summarize")

    variants = {str(row.get("variant") or "") for row in rows}
    comparisons = [
        comparison
        for comparison in AGENT_COMPARISONS + CAMPAIGN_COMPARISONS
        if set(comparison) <= variants
    ]
    by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_seed: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("category") or "unknown")].append(row)
        by_seed[int(row.get("random_seed"))].append(row)

    return {
        "schema_version": "3.0",
        "attempted_rows": len(rows),
        "failed_rows": sum(
            row.get("status") == "failed"
            or (row.get("metrics") or {}).get("completed") is False
            for row in rows
        ),
        "bootstrap": {
            "unit": "case",
            "seed": int(bootstrap_seed),
            "samples": int(bootstrap_samples),
            "interval": "percentile_95",
        },
        **_group_summary(rows),
        "by_category": {
            category: _group_summary(items)
            for category, items in sorted(by_category.items())
        },
        "by_seed": {
            str(seed): _group_summary(items)
            for seed, items in sorted(by_seed.items())
        },
        "paired_comparisons": {
            "%s__to__%s" % comparison: _comparison_summary(
                rows,
                comparison[0],
                comparison[1],
                bootstrap_seed=bootstrap_seed,
                bootstrap_samples=bootstrap_samples,
            )
            for comparison in comparisons
        },
    }


def summarize_results(
    results_path: Path,
    output_path: Optional[Path] = None,
    *,
    bootstrap_seed: int = 2026,
    bootstrap_samples: int = 10000,
) -> Dict[str, Any]:
    rows = [
        RunResult.from_dict(row).to_dict()
        for row in load_jsonl(results_path)
    ]
    payload = build_summary(
        rows,
        bootstrap_seed=bootstrap_seed,
        bootstrap_samples=bootstrap_samples,
    )
    payload["source"] = {
        "path": str(results_path.resolve()),
        "sha256": sha256_file(results_path),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        manifest = make_manifest(
            "drugminer-summary-v3",
            "summary",
            [results_path],
            seed=bootstrap_seed,
            models={
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_unit": "case",
            },
        )
        manifest["outputs"] = [{
            "path": str(output_path),
            "sha256": sha256_file(output_path),
            "rows": len(rows),
        }]
        output_path.with_suffix(".manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return payload
