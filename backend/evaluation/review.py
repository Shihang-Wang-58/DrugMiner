"""Blind expert-review export, agreement, and adjudication."""

import csv
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from evaluation.contracts import (
    RunResult,
    load_csv,
    load_jsonl,
    sha256_file,
    utc_now,
)
from ouroboros_agent.core.filesystem import write_private_text


SCORE_FIELDS = (
    "evidence_support",
    "novelty",
    "plausibility",
    "falsifiability",
    "feasibility",
    "overall",
)
CAMPAIGN_VARIANTS = {
    "campaign_critic_enabled",
    "campaign_critic_disabled",
}
RUBRIC_VERSION = "drugminer-campaign-expert-v1"


def _csv_text(fields: List[str], rows: Iterable[Dict[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue()


def _blind_response(value: str) -> str:
    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return str(value or "")
    if isinstance(payload, dict):
        payload.pop("case_id", None)
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def export_blind_pack(
    results_path: Path,
    output_path: Path,
    key_path: Path,
    seed: int = 2026,
) -> Dict[str, Any]:
    rows = [RunResult.from_dict(row).to_dict() for row in load_jsonl(results_path)]
    candidates = [
        row
        for row in rows
        if row.get("suite") == "drugminer-campaign"
        and row.get("variant") in CAMPAIGN_VARIANTS
        and row.get("status") == "completed"
    ]
    if not candidates:
        raise ValueError("No completed v3 Campaign results are available for review")
    run_ids = [row["run_id"] for row in candidates]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Campaign results contain duplicate run_id values")

    rng = random.Random(seed)
    rng.shuffle(candidates)
    mapping = {}
    pack_rows = []
    for row in candidates:
        blind_id = hashlib.sha256(
            ("%s:%s" % (seed, row["run_id"])).encode("utf-8")
        ).hexdigest()[:16]
        if blind_id in mapping:
            raise RuntimeError("Blind identifier collision")
        mapping[blind_id] = {
            "run_id": row["run_id"],
            "case_id": row["case_id"],
            "variant": row["variant"],
            "repeat": row["repeat"],
            "random_seed": row["random_seed"],
            "model_profile_id": row["model_profile"]["profile_id"],
        }
        pack_rows.append({
            "blind_id": blind_id,
            "response": _blind_response(row.get("response") or ""),
            **{field: "" for field in SCORE_FIELDS},
            "comments": "",
            "reviewer_id": "",
        })

    fields = ["blind_id", "response"] + list(SCORE_FIELDS) + [
        "comments",
        "reviewer_id",
    ]
    write_private_text(output_path, _csv_text(fields, pack_rows))
    key_payload = {
        "schema_version": "3.0",
        "rubric_version": RUBRIC_VERSION,
        "created_at": utc_now(),
        "seed": seed,
        "source_path": str(results_path.resolve()),
        "source_sha256": sha256_file(results_path),
        "pack_path": str(output_path.resolve()),
        "pack_sha256": sha256_file(output_path),
        "mapping": mapping,
    }
    write_private_text(
        key_path,
        json.dumps(key_payload, indent=2, sort_keys=True) + "\n",
    )
    return {
        "schema_version": "3.0",
        "cases": len(candidates),
        "pack": str(output_path),
        "pack_sha256": sha256_file(output_path),
        "key": str(key_path),
        "key_sha256": sha256_file(key_path),
        "rubric_version": RUBRIC_VERSION,
    }


def _weighted_kappa(
    left: List[int],
    right: List[int],
    minimum: int = 1,
    maximum: int = 5,
) -> float:
    size = maximum - minimum + 1
    observed = np.zeros((size, size), dtype=float)
    for a, b in zip(left, right):
        observed[a - minimum, b - minimum] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    weights = np.fromfunction(
        lambda i, j: ((i - j) / (size - 1)) ** 2,
        (size, size),
    )
    denominator = float((weights * expected).sum())
    return (
        1.0 - float((weights * observed).sum()) / denominator
        if denominator
        else 1.0
    )


def _icc_two_way_absolute(matrix: np.ndarray) -> float:
    n, k = matrix.shape
    grand = float(matrix.mean())
    row_means = matrix.mean(axis=1)
    column_means = matrix.mean(axis=0)
    ms_rows = k * float(((row_means - grand) ** 2).sum()) / max(1, n - 1)
    ms_columns = n * float(((column_means - grand) ** 2).sum()) / max(1, k - 1)
    residual = matrix - row_means[:, None] - column_means[None, :] + grand
    ms_error = float((residual ** 2).sum()) / max(
        1,
        (n - 1) * (k - 1),
    )
    denominator = (
        ms_rows
        + (k - 1) * ms_error
        + k * (ms_columns - ms_error) / n
    )
    return (ms_rows - ms_error) / denominator if denominator else 1.0


def _unique_rows(path: Path) -> Dict[str, Dict[str, str]]:
    rows = load_csv(path)
    identifiers = [row.get("blind_id") or "" for row in rows]
    if not identifiers or any(not item for item in identifiers):
        raise ValueError("%s contains an empty blind_id" % path)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("%s contains duplicate blind_id values" % path)
    return {row["blind_id"]: row for row in rows}


def _reviewer_id(rows: Dict[str, Dict[str, str]], path: Path) -> str:
    values = {
        str(row.get("reviewer_id") or "").strip()
        for row in rows.values()
    }
    if "" in values or len(values) != 1:
        raise ValueError(
            "%s must contain one non-empty, consistent reviewer_id" % path
        )
    return next(iter(values))


def _score(row: Dict[str, str], field: str, path: Path) -> int:
    raw = str(row.get(field) or "").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            "%s has a non-integer %s score" % (path, field)
        ) from exc
    if value < 1 or value > 5:
        raise ValueError("%s scores must be integers from 1 to 5" % field)
    return value


def import_reviews(
    reviewer_a: Path,
    reviewer_b: Path,
    key_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if key.get("rubric_version") != RUBRIC_VERSION:
        raise ValueError("Review key uses an unsupported rubric version")
    expected_ids = set((key.get("mapping") or {}).keys())
    if not expected_ids:
        raise ValueError("Review key contains no blind mappings")

    left = _unique_rows(reviewer_a)
    right = _unique_rows(reviewer_b)
    if set(left) != expected_ids:
        raise ValueError("Reviewer A does not cover the complete blind pack")
    if set(right) != expected_ids:
        raise ValueError("Reviewer B does not cover the complete blind pack")
    left_id = _reviewer_id(left, reviewer_a)
    right_id = _reviewer_id(right, reviewer_b)
    if left_id == right_id:
        raise ValueError("Two distinct reviewer_id values are required")

    common = sorted(expected_ids)
    agreements = {}
    disputes = []
    score_table = {}
    for item in common:
        score_table[item] = {}
    for field in SCORE_FIELDS:
        left_scores = [_score(left[item], field, reviewer_a) for item in common]
        right_scores = [_score(right[item], field, reviewer_b) for item in common]
        agreements[field] = {
            "quadratic_weighted_kappa": _weighted_kappa(
                left_scores,
                right_scores,
            )
        }
        for item, left_score, right_score in zip(
            common,
            left_scores,
            right_scores,
        ):
            score_table[item][field] = {
                "reviewer_a": left_score,
                "reviewer_b": right_score,
            }
            if abs(left_score - right_score) >= 2:
                disputes.append({
                    "blind_id": item,
                    "field": field,
                    "reviewer_a_score": left_score,
                    "reviewer_b_score": right_score,
                    "adjudicated_score": None,
                    "adjudicator_id": None,
                    "rationale": None,
                })

    overall_matrix = np.asarray(
        [
            [
                score_table[item]["overall"]["reviewer_a"],
                score_table[item]["overall"]["reviewer_b"],
            ]
            for item in common
        ],
        dtype=float,
    )
    payload = {
        "schema_version": "3.0",
        "rubric_version": RUBRIC_VERSION,
        "created_at": utc_now(),
        "reviewers": [left_id, right_id],
        "reviewer_files": [
            {"path": str(reviewer_a.resolve()), "sha256": sha256_file(reviewer_a)},
            {"path": str(reviewer_b.resolve()), "sha256": sha256_file(reviewer_b)},
        ],
        "key_sha256": sha256_file(key_path),
        "n_cases": len(common),
        "agreements": agreements,
        "overall_icc_absolute": _icc_two_way_absolute(overall_matrix),
        "scores": score_table,
        "disputes": disputes,
        "adjudication": {
            "required": bool(disputes),
            "complete": not disputes,
            "adjudicator_id": None,
            "file": None,
        },
        "review_complete": not disputes,
    }
    write_private_text(
        output_path,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )
    return payload


def export_adjudication_template(
    agreement_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    disputes = list(agreement.get("disputes") or [])
    fields = [
        "blind_id",
        "field",
        "reviewer_a_score",
        "reviewer_b_score",
        "adjudicated_score",
        "adjudicator_id",
        "rationale",
    ]
    rows = [
        {
            "blind_id": row["blind_id"],
            "field": row["field"],
            "reviewer_a_score": row["reviewer_a_score"],
            "reviewer_b_score": row["reviewer_b_score"],
            "adjudicated_score": "",
            "adjudicator_id": "",
            "rationale": "",
        }
        for row in disputes
    ]
    write_private_text(output_path, _csv_text(fields, rows))
    return {
        "schema_version": "3.0",
        "disputes": len(rows),
        "template": str(output_path),
        "sha256": sha256_file(output_path),
    }


def apply_adjudication(
    agreement_path: Path,
    adjudication_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    expected = {
        (str(row["blind_id"]), str(row["field"])): row
        for row in agreement.get("disputes") or []
    }
    rows = load_csv(adjudication_path)
    observed_keys = [
        (str(row.get("blind_id") or ""), str(row.get("field") or ""))
        for row in rows
    ]
    if len(observed_keys) != len(set(observed_keys)):
        raise ValueError("Adjudication file contains duplicate blind_id/field pairs")
    if set(observed_keys) != set(expected):
        raise ValueError("Adjudication file does not cover every dispute exactly once")

    if not expected:
        payload = dict(agreement)
        payload["created_at"] = utc_now()
        payload["source_agreement"] = {
            "path": str(agreement_path.resolve()),
            "sha256": sha256_file(agreement_path),
        }
        payload["adjudication"] = {
            "required": False,
            "complete": True,
            "adjudicator_id": None,
            "file": {
                "path": str(adjudication_path.resolve()),
                "sha256": sha256_file(adjudication_path),
            },
        }
        payload["review_complete"] = True
        write_private_text(
            output_path,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
        )
        return payload

    adjudicator_ids = {
        str(row.get("adjudicator_id") or "").strip()
        for row in rows
    }
    if "" in adjudicator_ids or len(adjudicator_ids) != 1:
        raise ValueError(
            "Adjudication file must contain one consistent adjudicator_id"
        )
    adjudicator_id = next(iter(adjudicator_ids))
    if adjudicator_id in set(agreement.get("reviewers") or []):
        raise ValueError("Adjudicator must be distinct from both reviewers")

    resolved = {}
    for row in rows:
        key = (str(row["blind_id"]), str(row["field"]))
        score = _score(row, "adjudicated_score", adjudication_path)
        rationale = str(row.get("rationale") or "").strip()
        if not rationale:
            raise ValueError("Every adjudication requires a rationale")
        resolved[key] = {
            **expected[key],
            "adjudicated_score": score,
            "adjudicator_id": adjudicator_id,
            "rationale": rationale,
        }

    payload = dict(agreement)
    payload["created_at"] = utc_now()
    payload["source_agreement"] = {
        "path": str(agreement_path.resolve()),
        "sha256": sha256_file(agreement_path),
    }
    payload["disputes"] = [
        resolved[(str(row["blind_id"]), str(row["field"]))]
        for row in agreement.get("disputes") or []
    ]
    payload["adjudication"] = {
        "required": bool(resolved),
        "complete": True,
        "adjudicator_id": adjudicator_id,
        "file": {
            "path": str(adjudication_path.resolve()),
            "sha256": sha256_file(adjudication_path),
        },
    }
    payload["review_complete"] = True
    write_private_text(
        output_path,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )
    return payload
