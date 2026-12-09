#!/usr/bin/env python3
"""Validate the v3 benchmark inventory and evidence-backed release gates."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.case_review import validate_case_seal
from evaluation.contracts import (
    BenchmarkCase,
    ModelProfile,
    RunResult,
    get_model_profile,
    load_benchmark_cases,
    load_csv,
    load_jsonl,
    load_model_profiles,
    sha256_file,
)
from evaluation.scoring import aggregate
from evaluation.review import RUBRIC_VERSION, SCORE_FIELDS


ROOT = Path(__file__).resolve().parents[1]


def _root_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_cases(
    path: Path,
    label: str,
    errors: List[str],
) -> List[BenchmarkCase]:
    if not path.is_file():
        errors.append("missing %s: %s" % (label, _display(path)))
        return []
    try:
        return load_benchmark_cases(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append("invalid %s %s: %s" % (label, _display(path), exc))
        return []


def _count(
    values: Sequence[Any],
    expected: int,
    label: str,
    errors: List[str],
) -> None:
    if len(values) != expected:
        errors.append(
            "%s count is %d; expected %d"
            % (label, len(values), expected)
        )


def _unique_cases(
    cases: Sequence[BenchmarkCase],
    label: str,
    errors: List[str],
) -> None:
    identifiers = [case.case_id for case in cases]
    if len(identifiers) != len(set(identifiers)):
        errors.append("%s contains duplicate case_id values" % label)


def _categories(
    cases: Sequence[BenchmarkCase],
) -> Dict[str, int]:
    return dict(Counter(case.category for case in cases))


def _validate_category_counts(
    cases: Sequence[BenchmarkCase],
    expected: Dict[str, int],
    label: str,
    errors: List[str],
) -> None:
    observed = Counter(case.category for case in cases)
    if observed != Counter(expected):
        errors.append(
            "%s category counts are %r; expected %r"
            % (label, dict(observed), expected)
        )


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(".manifest.json")


def _validate_manifest(path: Path, errors: List[str]) -> None:
    manifest_path = _manifest_path(path)
    if not manifest_path.is_file():
        errors.append("missing result manifest: %s" % _display(manifest_path))
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append("invalid result manifest %s: %s" % (_display(manifest_path), exc))
        return
    output = next(
        (
            row
            for row in manifest.get("outputs") or []
            if Path(str(row.get("path") or "")).name == path.name
        ),
        None,
    )
    if not output or output.get("sha256") != sha256_file(path):
        errors.append(
            "result manifest checksum mismatch: %s" % _display(manifest_path)
        )


def _case_release_errors(
    cases: Sequence[BenchmarkCase],
    label: str,
    minimum_reviewers: int,
    errors: List[str],
) -> None:
    unsealed = []
    ineligible = []
    insufficient_review = []
    unreproducible = []
    for case in cases:
        review = case.review
        if (
            review.get("status") != "sealed"
            or not review.get("sealed_at")
        ):
            unsealed.append(case.case_id)
        if case.metadata.get("release_eligible") is not True:
            ineligible.append(case.case_id)
        if (
            len(set(review.get("reviewers") or [])) < minimum_reviewers
            or not review.get("adjudicator")
        ):
            insufficient_review.append(case.case_id)
        if (
            case.fixture.get("mode") == "online"
            or not case.fixture.get("digest")
            or not case.fixture.get("as_of")
        ):
            unreproducible.append(case.case_id)
    for description, values in (
        ("unsealed", unsealed),
        ("not release eligible", ineligible),
        ("missing two-reviewer/adjudicator record", insufficient_review),
        ("not frozen to an offline/replay fixture", unreproducible),
    ):
        if values:
            errors.append(
                "%s %s cases: %d" % (label, description, len(values))
            )


def _validate_case_seal_evidence(
    path: Path,
    cases: Sequence[BenchmarkCase],
    label: str,
    errors: List[str],
) -> Dict[str, Any]:
    try:
        return validate_case_seal(path, cases)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(
            "%s case seal evidence is invalid: %s" % (label, exc)
        )
        return {}


def _load_results(path: Path, label: str, errors: List[str]) -> List[Dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        errors.append("missing %s result: %s" % (label, _display(path)))
        return []
    try:
        rows = [RunResult.from_dict(row).to_dict() for row in load_jsonl(path)]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append("invalid %s result %s: %s" % (label, _display(path), exc))
        return []
    _validate_manifest(path, errors)
    return rows


def _expected_keys(
    case_ids: Iterable[str],
    variants: Iterable[str],
    repeats: int,
    seeds: Sequence[int],
    profile_id: str,
) -> set:
    return {
        (
            case_id,
            variant,
            repeat,
            int(seeds[(repeat - 1) % len(seeds)]),
            profile_id,
        )
        for case_id in case_ids
        for variant in variants
        for repeat in range(1, repeats + 1)
    }


def _matrix_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        row.get("case_id"),
        row.get("variant"),
        row.get("repeat"),
        row.get("random_seed"),
        (row.get("model_profile") or {}).get("profile_id"),
    )


def _validate_matrix(
    rows: Sequence[Dict[str, Any]],
    *,
    label: str,
    cases: Sequence[BenchmarkCase],
    variants: Sequence[str],
    repeats: int,
    seeds: Sequence[int],
    profile_id: str,
    required_case_count: Optional[int],
    required_categories: Optional[Dict[str, int]],
    model_profile: Optional[ModelProfile],
    errors: List[str],
) -> None:
    case_map = {case.case_id: case for case in cases}
    observed_case_ids = {str(row.get("case_id")) for row in rows}
    if required_case_count is not None and len(observed_case_ids) != required_case_count:
        errors.append(
            "%s contains %d distinct cases; expected %d"
            % (label, len(observed_case_ids), required_case_count)
        )
    if required_categories is not None:
        selected_cases = [
            case_map[case_id]
            for case_id in observed_case_ids
            if case_id in case_map
        ]
        _validate_category_counts(
            selected_cases,
            required_categories,
            "%s selected cases" % label,
            errors,
        )
    unknown_cases = sorted(observed_case_ids - set(case_map))
    if unknown_cases:
        errors.append("%s contains unknown case IDs: %d" % (label, len(unknown_cases)))
    selected_case_ids = sorted(observed_case_ids & set(case_map))
    expected = _expected_keys(
        selected_case_ids,
        variants,
        repeats,
        seeds,
        profile_id,
    )
    observed = [_matrix_key(row) for row in rows]
    if len(observed) != len(set(observed)):
        errors.append("%s contains duplicate matrix rows" % label)
    if set(observed) != expected:
        missing = len(expected - set(observed))
        extra = len(set(observed) - expected)
        errors.append(
            "%s matrix is incomplete: %d rows, %d expected, %d missing, %d extra"
            % (label, len(rows), len(expected), missing, extra)
        )
    for row in rows:
        if (
            model_profile is not None
            and row.get("model_profile")
            != model_profile.run_descriptor(
                seed=int(row.get("random_seed")),
            )
        ):
            errors.append("%s model profile descriptor mismatch" % label)
            break
        case = case_map.get(str(row.get("case_id")))
        if case and row.get("input_digest") != case.input_digest():
            errors.append(
                "%s input digest mismatch for %s"
                % (label, case.case_id)
            )
            break


def _mean(values: Iterable[Any]) -> Optional[float]:
    observed = [float(value) for value in values if value is not None]
    return sum(observed) / len(observed) if observed else None


def _agent_metric_gates(
    rows: Sequence[Dict[str, Any]],
    thresholds: Dict[str, Any],
    errors: List[str],
) -> Dict[str, Any]:
    summary = aggregate(rows)
    claim_linkage = summary["factual_claim_linkage_rate"]
    observed = {
        "fabricated_identifiers": summary["fabricated_identifier_count"],
        "source_resolution": summary["source_resolution_rate"],
        "claim_linkage": claim_linkage,
        "top8_tool_recall": summary["top8_tool_recall"],
        "argument_validity": summary["argument_validity_rate"],
    }
    comparisons = (
        (
            "fabricated identifiers",
            observed["fabricated_identifiers"],
            lambda value: value <= thresholds["maximum_fabricated_identifiers"],
        ),
        (
            "source resolution",
            observed["source_resolution"],
            lambda value: value >= thresholds["minimum_source_resolution"],
        ),
        (
            "factual claim linkage",
            observed["claim_linkage"],
            lambda value: value >= thresholds["minimum_claim_linkage"],
        ),
        (
            "top-8 tool recall",
            observed["top8_tool_recall"],
            lambda value: value >= thresholds["minimum_top8_tool_recall"],
        ),
        (
            "argument validity",
            observed["argument_validity"],
            lambda value: value >= thresholds["minimum_argument_validity"],
        ),
    )
    for label, value, predicate in comparisons:
        if value is None or not predicate(value):
            errors.append("Agent release gate failed: %s" % label)
    return observed


def _valid_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _review_score(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= 5
    )


def _validate_hashed_artifact(
    record: Any,
    label: str,
    errors: List[str],
) -> Optional[Path]:
    if not isinstance(record, dict):
        errors.append("%s record is missing" % label)
        return None
    path_value = str(record.get("path") or "").strip()
    digest = str(record.get("sha256") or "")
    if not path_value:
        errors.append("%s path is missing" % label)
        return None
    if not _valid_sha256(digest):
        errors.append("%s SHA-256 is invalid" % label)
        return None
    path = _root_path(path_value)
    if not path.is_file():
        errors.append("missing %s: %s" % (label, _display(path)))
        return None
    if sha256_file(path) != digest:
        errors.append("%s checksum mismatch: %s" % (label, _display(path)))
        return None
    return path


def _validate_review(
    path: Path,
    expected_cases: int,
    errors: List[str],
    *,
    source_results_path: Optional[Path] = None,
    source_rows: Sequence[Dict[str, Any]] = (),
    key_path: Optional[Path] = None,
    adjudication_threshold: int = 2,
) -> Dict[str, Any]:
    if not path.is_file():
        errors.append("missing adjudicated expert review: %s" % _display(path))
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append("invalid expert review: %s" % exc)
        return {}

    if payload.get("schema_version") != "3.0":
        errors.append("expert review must use schema_version 3.0")
    if payload.get("rubric_version") != RUBRIC_VERSION:
        errors.append("expert review uses an unsupported rubric version")

    raw_reviewers = payload.get("reviewers")
    reviewers = (
        [str(item).strip() for item in raw_reviewers]
        if isinstance(raw_reviewers, list)
        else []
    )
    if (
        len(reviewers) != 2
        or any(not item for item in reviewers)
        or len(set(reviewers)) != 2
    ):
        errors.append("expert review must contain two distinct reviewers")

    scores = payload.get("scores")
    if not isinstance(scores, dict):
        errors.append("expert review score table is missing")
        scores = {}
    blind_ids = set(scores)
    if int(payload.get("n_cases") or 0) != expected_cases:
        errors.append(
            "expert review covers %d cases; expected %d"
            % (int(payload.get("n_cases") or 0), expected_cases)
        )
    if len(scores) != expected_cases:
        errors.append(
            "expert review score table contains %d cases; expected %d"
            % (len(scores), expected_cases)
        )

    score_table_valid = True
    for blind_id, dimensions in scores.items():
        if not str(blind_id).strip() or not isinstance(dimensions, dict):
            score_table_valid = False
            continue
        if set(dimensions) != set(SCORE_FIELDS):
            score_table_valid = False
            continue
        for field in SCORE_FIELDS:
            pair = dimensions.get(field)
            if (
                not isinstance(pair, dict)
                or set(pair) != {"reviewer_a", "reviewer_b"}
                or not _review_score(pair.get("reviewer_a"))
                or not _review_score(pair.get("reviewer_b"))
            ):
                score_table_valid = False
    if not score_table_valid:
        errors.append("expert review score table is incomplete or invalid")

    agreements = payload.get("agreements")
    agreement_valid = isinstance(agreements, dict) and set(agreements) == set(
        SCORE_FIELDS
    )
    if agreement_valid:
        for field in SCORE_FIELDS:
            item = agreements.get(field)
            value = (
                item.get("quadratic_weighted_kappa")
                if isinstance(item, dict)
                else None
            )
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not -1.000001 <= float(value) <= 1.000001
            ):
                agreement_valid = False
                break
    if not agreement_valid:
        errors.append("expert review agreement statistics are incomplete or invalid")
    icc = payload.get("overall_icc_absolute")
    if (
        isinstance(icc, bool)
        or not isinstance(icc, (int, float))
        or not math.isfinite(float(icc))
    ):
        errors.append("expert review overall ICC is missing or invalid")

    reviewer_files = payload.get("reviewer_files")
    if not isinstance(reviewer_files, list) or len(reviewer_files) != 2:
        errors.append("expert review must retain two reviewer file records")
        reviewer_files = []
    for index, record in enumerate(reviewer_files[:2]):
        reviewer_path = _validate_hashed_artifact(
            record,
            "reviewer %s file" % ("A" if index == 0 else "B"),
            errors,
        )
        if reviewer_path is None:
            continue
        try:
            rows = load_csv(reviewer_path)
        except (OSError, csv.Error) as exc:
            errors.append("invalid reviewer file %s: %s" % (_display(reviewer_path), exc))
            continue
        observed_ids = [str(row.get("blind_id") or "") for row in rows]
        if (
            len(observed_ids) != len(set(observed_ids))
            or set(observed_ids) != blind_ids
        ):
            errors.append("reviewer file blind IDs do not match the score table")
            continue
        expected_reviewer = reviewers[index] if len(reviewers) == 2 else None
        observed_reviewers = {
            str(row.get("reviewer_id") or "").strip()
            for row in rows
        }
        if observed_reviewers != {expected_reviewer}:
            errors.append("reviewer file identity does not match the review record")
        score_key = "reviewer_a" if index == 0 else "reviewer_b"
        for row in rows:
            blind_id = str(row["blind_id"])
            for field in SCORE_FIELDS:
                try:
                    observed_score = int(str(row.get(field) or "").strip())
                except ValueError:
                    observed_score = None
                expected_score = (
                    (scores.get(blind_id) or {}).get(field) or {}
                ).get(score_key)
                if observed_score != expected_score:
                    errors.append("reviewer file scores do not match the review record")
                    break
            else:
                continue
            break

    key_payload: Dict[str, Any] = {}
    if key_path is None:
        errors.append("expert review key path is not configured")
    elif not key_path.is_file():
        errors.append("missing private expert review key: %s" % _display(key_path))
    else:
        key_digest = sha256_file(key_path)
        if payload.get("key_sha256") != key_digest:
            errors.append("expert review key checksum does not match the private key")
        try:
            key_payload = json.loads(key_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append("invalid private expert review key: %s" % exc)
            key_payload = {}

    mapping = key_payload.get("mapping") if key_payload else {}
    if key_payload:
        if (
            key_payload.get("schema_version") != "3.0"
            or key_payload.get("rubric_version") != RUBRIC_VERSION
        ):
            errors.append("private expert review key uses an invalid contract")
        if not isinstance(mapping, dict) or set(mapping) != blind_ids:
            errors.append("private review mapping does not match reviewed blind IDs")
            mapping = {}

        pack_path = _validate_hashed_artifact(
            {
                "path": key_payload.get("pack_path"),
                "sha256": key_payload.get("pack_sha256"),
            },
            "original blind review pack",
            errors,
        )
        if pack_path is not None:
            try:
                pack_rows = load_csv(pack_path)
            except (OSError, csv.Error) as exc:
                errors.append("invalid blind review pack: %s" % exc)
            else:
                pack_ids = [str(row.get("blind_id") or "") for row in pack_rows]
                if (
                    len(pack_ids) != len(set(pack_ids))
                    or set(pack_ids) != set(mapping)
                ):
                    errors.append("blind review pack IDs do not match the private key")
                if pack_rows and (
                    "case_id" in pack_rows[0]
                    or "variant" in pack_rows[0]
                ):
                    errors.append("blind review pack exposes case or variant identity")
                if any(
                    str(row.get(field) or "").strip()
                    for row in pack_rows
                    for field in SCORE_FIELDS
                ):
                    errors.append("original blind review pack contains reviewer scores")

        if source_results_path is None or not source_results_path.is_file():
            errors.append("Campaign result is unavailable for review provenance")
        elif key_payload.get("source_sha256") != sha256_file(source_results_path):
            errors.append("private review key is not bound to the Campaign result")

        run_map = {
            str(row.get("run_id") or ""): row
            for row in source_rows
        }
        mapped_run_ids = {
            str(item.get("run_id") or "")
            for item in mapping.values()
            if isinstance(item, dict)
        }
        if (
            len(run_map) != len(source_rows)
            or mapped_run_ids != set(run_map)
            or len(mapping) != len(run_map)
        ):
            errors.append("private review mapping does not cover Campaign runs exactly")
        else:
            for item in mapping.values():
                run = run_map[str(item["run_id"])]
                expected_mapping = {
                    "case_id": run.get("case_id"),
                    "variant": run.get("variant"),
                    "repeat": run.get("repeat"),
                    "random_seed": run.get("random_seed"),
                    "model_profile_id": (
                        run.get("model_profile") or {}
                    ).get("profile_id"),
                }
                observed_mapping = {
                    key: item.get(key)
                    for key in expected_mapping
                }
                if observed_mapping != expected_mapping:
                    errors.append(
                        "private review mapping metadata does not match Campaign runs"
                    )
                    break

    reviewer_dispute_keys = set()
    if score_table_valid:
        for blind_id, dimensions in scores.items():
            for field in SCORE_FIELDS:
                pair = dimensions[field]
                if abs(pair["reviewer_a"] - pair["reviewer_b"]) >= adjudication_threshold:
                    reviewer_dispute_keys.add((str(blind_id), field))

    disputes = payload.get("disputes")
    if not isinstance(disputes, list):
        errors.append("expert review disputes must be a list")
        disputes = []
    dispute_keys = [
        (str(row.get("blind_id") or ""), str(row.get("field") or ""))
        for row in disputes
        if isinstance(row, dict)
    ]
    if (
        len(dispute_keys) != len(set(dispute_keys))
        or set(dispute_keys) != reviewer_dispute_keys
    ):
        errors.append("expert review dispute inventory does not match reviewer scores")

    adjudication = payload.get("adjudication")
    adjudication = adjudication if isinstance(adjudication, dict) else {}
    required = bool(reviewer_dispute_keys)
    if adjudication.get("required") is not required:
        errors.append("expert review adjudication requirement is inconsistent")
    if adjudication.get("complete") is not True:
        errors.append("expert review adjudication is not finalized")
    adjudicator_id = str(adjudication.get("adjudicator_id") or "").strip()
    if required and (
        not adjudicator_id
        or adjudicator_id in set(reviewers)
    ):
        errors.append("expert-review disputes lack a distinct adjudicator")

    for row in disputes:
        if not isinstance(row, dict):
            continue
        key = (str(row.get("blind_id") or ""), str(row.get("field") or ""))
        pair = (
            (scores.get(key[0]) or {}).get(key[1]) or {}
        )
        if (
            row.get("reviewer_a_score") != pair.get("reviewer_a")
            or row.get("reviewer_b_score") != pair.get("reviewer_b")
            or not _review_score(row.get("adjudicated_score"))
            or str(row.get("adjudicator_id") or "").strip() != adjudicator_id
            or not str(row.get("rationale") or "").strip()
        ):
            errors.append("expert-review dispute resolution is invalid")
            break

    adjudication_path = _validate_hashed_artifact(
        adjudication.get("file"),
        "adjudication input",
        errors,
    )
    if adjudication_path is not None:
        try:
            adjudication_rows = load_csv(adjudication_path)
        except (OSError, csv.Error) as exc:
            errors.append("invalid adjudication input: %s" % exc)
        else:
            observed = {
                (str(row.get("blind_id") or ""), str(row.get("field") or ""))
                for row in adjudication_rows
            }
            if observed != reviewer_dispute_keys:
                errors.append("adjudication input does not cover every dispute exactly")

    source_agreement_path = _validate_hashed_artifact(
        payload.get("source_agreement"),
        "source review agreement",
        errors,
    )
    if source_agreement_path is not None:
        try:
            source_agreement = json.loads(
                source_agreement_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            errors.append("invalid source review agreement: %s" % exc)
        else:
            for key in ("key_sha256", "reviewers", "n_cases", "scores"):
                if source_agreement.get(key) != payload.get(key):
                    errors.append(
                        "adjudicated review does not match its source agreement"
                    )
                    break

    if payload.get("review_complete") is not True:
        errors.append("expert review is not complete")
    return payload


def _validate_labbench2(
    config: Dict[str, Any],
    errors: List[str],
) -> Dict[str, Any]:
    observed = {}
    for tag, expected_count in config["external"]["labbench2"]["tags"].items():
        path = _root_path(config["external"]["labbench2"]["results"][tag])
        if not path.is_file():
            errors.append("missing LABBench2 %s report: %s" % (tag, _display(path)))
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append("invalid LABBench2 %s report: %s" % (tag, exc))
            continue
        summary = report.get("summary") or {}
        count = int(summary.get("total_questions") or 0)
        observed[tag] = {
            "tasks": count,
            "failures": int(summary.get("total_failures") or 0),
            "accuracy": (summary.get("average_scores") or {}).get("HybridEvaluator"),
        }
        if count != int(expected_count):
            errors.append(
                "LABBench2 %s evaluated %d tasks; expected %d"
                % (tag, count, int(expected_count))
            )
        _validate_manifest(path, errors)
    return observed


def _validate_smdd(
    config: Dict[str, Any],
    errors: List[str],
) -> Dict[str, Any]:
    path = _root_path(config["external"]["smdd_lite"]["result"])
    if not path.is_file():
        errors.append("missing SMDD-Lite result: %s" % _display(path))
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append("invalid SMDD-Lite result: %s" % exc)
        return {}
    summary = payload.get("evaluator_summary") or {}
    total = int(summary.get("tasks_evaluated") or 0)
    expected = int(config["external"]["smdd_lite"]["required_tasks"])
    if total != expected:
        errors.append("SMDD-Lite evaluated %d tasks; expected %d" % (total, expected))
    accounted = sum(
        int(summary.get(key) or 0)
        for key in ("tasks_passed", "tasks_failed", "tasks_errored")
    )
    if accounted != total:
        errors.append("SMDD-Lite summary does not account for every task")
    _validate_manifest(path, errors)
    return {
        "tasks": total,
        "passed": int(summary.get("tasks_passed") or 0),
        "failed": int(summary.get("tasks_failed") or 0),
        "errored": int(summary.get("tasks_errored") or 0),
    }


def _validate_reliability(
    config: Dict[str, Any],
    errors: List[str],
) -> Dict[str, Any]:
    path = _root_path(config["reliability"]["result"])
    if not path.is_file():
        errors.append("missing reliability result: %s" % _display(path))
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append("invalid reliability result: %s" % exc)
        return {}
    gates = payload.get("gates") or {}
    for key, required in config["release_gates"].items():
        if isinstance(required, bool) and gates.get(key) is not required:
            errors.append("reliability release gate failed: %s" % key)
    _validate_manifest(path, errors)
    return gates


def _external_inventory(
    config: Dict[str, Any],
    errors: List[str],
    warnings: List[str],
) -> Dict[str, Any]:
    path = _root_path(config["external"]["suite_config"])
    if not path.is_file():
        errors.append("missing external suite config: %s" % _display(path))
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        suites = payload["suites"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        errors.append("invalid external suite config: %s" % exc)
        return {}
    if payload.get("schema_version") != "3.0":
        errors.append("external suite config must use schema_version 3.0")
    for name in ("labbench2", "smdd_lite"):
        suite = suites.get(name) or {}
        for key in ("commit", "dataset_revision"):
            if len(str(suite.get(key) or "")) != 40:
                errors.append("%s %s must be a full revision" % (name, key))
    labbench = suites.get("labbench2") or {}
    if labbench.get("license") != "CC-BY-SA-4.0":
        errors.append("LABBench2 license metadata is missing or unexpected")
    smdd = suites.get("smdd_lite") or {}
    if smdd.get("dataset_license") != "Apache-2.0":
        errors.append("SMDD dataset license metadata is missing or unexpected")
    if smdd.get("source_license") == "not-declared":
        warnings.append(
            "SMDD-Bench source repository has no declared license; do not redistribute it."
        )
    if int(smdd.get("required_tasks") or 0) != 100:
        errors.append("SMDD-Lite must pin exactly 100 tasks")
    for key in ("task_file_sha256", "dataset_file_sha256"):
        if len(str(smdd.get(key) or "")) != 64:
            errors.append("SMDD-Lite %s must be a SHA-256 digest" % key)
    return suites


def validate_inventory(release: bool = False) -> Dict[str, Any]:
    config_path = ROOT / "evaluation" / "benchmark_config.json"
    errors: List[str] = []
    warnings: List[str] = []
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "release_mode": release,
            "counts": {},
            "warnings": [],
            "errors": ["invalid benchmark_config.json: %s" % exc],
        }
    if config.get("schema_version") != "3.0":
        errors.append("benchmark_config.json must use schema_version 3.0")

    try:
        default_profile, profiles = load_model_profiles(
            _root_path(config["models"]["catalog"])
        )
        del default_profile
        for key in ("primary_profile", "secondary_profile"):
            if config["models"][key] not in profiles:
                errors.append("unknown configured model profile: %s" % config["models"][key])
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        profiles = {}
        errors.append("invalid model profile catalog: %s" % exc)

    agent_dev_path = _root_path(config["agent"]["dev_file"])
    agent_dev = _load_cases(agent_dev_path, "Agent dev cases", errors)
    _count(agent_dev, int(config["agent"]["required_dev_cases"]), "Agent dev case", errors)
    _unique_cases(agent_dev, "Agent dev cases", errors)
    if any(case.split != "dev" for case in agent_dev):
        errors.append("all Agent dev cases must use split=dev")
    if any(case.metadata.get("release_eligible") is not True for case in agent_dev):
        warnings.append(
            "Agent dev cases are seeded candidates; expert-curated assertions are still required."
        )

    campaign_dev_path = _root_path(config["campaign"]["dev_file"])
    campaign_dev = _load_cases(
        campaign_dev_path,
        "Campaign development cases",
        errors,
    )
    _count(
        campaign_dev,
        int(config["campaign"]["required_cases"]),
        "Campaign development case",
        errors,
    )
    _unique_cases(campaign_dev, "Campaign development cases", errors)
    _validate_category_counts(
        campaign_dev,
        config["campaign"]["categories"],
        "Campaign development",
        errors,
    )
    if any(
        case.metadata.get("release_eligible") is not True
        for case in campaign_dev
    ):
        warnings.append(
            "Campaign development cases are draft candidates; use a separate "
            "sealed test set for release evaluation."
        )

    campaign_test_value = os.getenv(config["campaign"]["test_file_env"])
    campaign_test_path = (
        _root_path(campaign_test_value)
        if campaign_test_value
        else None
    )
    campaign_test: List[BenchmarkCase] = []
    if campaign_test_path:
        campaign_test = _load_cases(
            campaign_test_path,
            "sealed Campaign test cases",
            errors,
        )
        _unique_cases(
            campaign_test,
            "sealed Campaign test cases",
            errors,
        )
        if campaign_test:
            _count(
                campaign_test,
                int(config["campaign"]["required_cases"]),
                "sealed Campaign test case",
                errors,
            )
            _validate_category_counts(
                campaign_test,
                config["campaign"]["categories"],
                "sealed Campaign test",
                errors,
            )
            if any(case.split != "test" for case in campaign_test):
                errors.append(
                    "all sealed Campaign cases must use split=test"
                )
    else:
        warnings.append(
            "%s is not set; sealed Campaign cases remain outside Git as intended."
            % config["campaign"]["test_file_env"]
        )

    sealed_value = os.getenv(config["agent"]["test_file_env"])
    sealed_path = _root_path(sealed_value) if sealed_value else None
    sealed_cases: List[BenchmarkCase] = []
    if sealed_path:
        sealed_cases = _load_cases(sealed_path, "sealed Agent test cases", errors)
        _unique_cases(sealed_cases, "sealed Agent test cases", errors)
        if sealed_cases:
            _count(
                sealed_cases,
                int(config["agent"]["required_test_cases"]),
                "sealed Agent test case",
                errors,
            )
            _validate_category_counts(
                sealed_cases,
                config["agent"]["categories"],
                "sealed Agent test",
                errors,
            )
            if any(case.split != "test" for case in sealed_cases):
                errors.append("all sealed Agent cases must use split=test")
    else:
        warnings.append(
            "%s is not set; sealed test cases remain outside Git as intended."
            % config["agent"]["test_file_env"]
        )

    suites = _external_inventory(config, errors, warnings)

    release_observed: Dict[str, Any] = {}
    if release:
        if not sealed_cases:
            errors.append("release requires the external 60-case sealed Agent test set")
        if not campaign_test:
            errors.append(
                "release requires the external 18-case sealed Campaign test set"
            )
        policy = config["case_release_policy"]
        _case_release_errors(
            sealed_cases,
            "Agent test",
            int(policy["minimum_reviewers"]),
            errors,
        )
        _case_release_errors(
            campaign_test,
            "Campaign test",
            int(policy["minimum_reviewers"]),
            errors,
        )
        release_observed["case_seals"] = {}
        if sealed_path and sealed_cases:
            release_observed["case_seals"]["agent"] = (
                _validate_case_seal_evidence(
                    sealed_path,
                    sealed_cases,
                    "Agent test",
                    errors,
                )
            )
        if campaign_test_path and campaign_test:
            release_observed["case_seals"]["campaign"] = (
                _validate_case_seal_evidence(
                    campaign_test_path,
                    campaign_test,
                    "Campaign test",
                    errors,
                )
            )

        primary_profile = config["models"]["primary_profile"]
        secondary_profile = config["models"]["secondary_profile"]
        primary_path = _root_path(config["agent"]["primary_result"])
        secondary_path = _root_path(config["agent"]["secondary_result"])
        campaign_result_path = _root_path(config["campaign"]["result"])
        primary_rows = _load_results(primary_path, "primary Agent matrix", errors)
        secondary_rows = _load_results(secondary_path, "secondary Agent matrix", errors)
        campaign_rows = _load_results(campaign_result_path, "Campaign matrix", errors)

        if primary_rows:
            _validate_matrix(
                primary_rows,
                label="primary Agent",
                cases=sealed_cases,
                variants=config["agent"]["variants"],
                repeats=int(config["agent"]["repeats"]),
                seeds=config["agent"]["random_seeds"],
                profile_id=primary_profile,
                required_case_count=int(config["agent"]["required_test_cases"]),
                required_categories=config["agent"]["categories"],
                model_profile=(
                    profiles[primary_profile]
                    if primary_profile in profiles
                    else None
                ),
                errors=errors,
            )
            release_observed["agent_metrics"] = _agent_metric_gates(
                primary_rows,
                config["release_gates"],
                errors,
            )
        if secondary_rows:
            policy_secondary = config["models"]["secondary_policy"]
            _validate_matrix(
                secondary_rows,
                label="secondary Agent",
                cases=sealed_cases,
                variants=policy_secondary["variants"],
                repeats=int(policy_secondary["repeats"]),
                seeds=policy_secondary["random_seeds"],
                profile_id=secondary_profile,
                required_case_count=int(policy_secondary["required_cases"]),
                required_categories=policy_secondary["categories"],
                model_profile=(
                    profiles[secondary_profile]
                    if secondary_profile in profiles
                    else None
                ),
                errors=errors,
            )
        if campaign_rows:
            _validate_matrix(
                campaign_rows,
                label="Campaign",
                cases=campaign_test,
                variants=config["campaign"]["variants"],
                repeats=int(config["campaign"]["repeats"]),
                seeds=config["campaign"]["random_seeds"],
                profile_id=primary_profile,
                required_case_count=int(config["campaign"]["required_cases"]),
                required_categories=config["campaign"]["categories"],
                model_profile=(
                    profiles[primary_profile]
                    if primary_profile in profiles
                    else None
                ),
                errors=errors,
            )

        expected_reviews = (
            int(config["campaign"]["required_cases"])
            * len(config["campaign"]["variants"])
            * int(config["campaign"]["repeats"])
        )
        release_observed["expert_review"] = _validate_review(
            _root_path(config["campaign"]["review_result"]),
            expected_reviews,
            errors,
            source_results_path=campaign_result_path,
            source_rows=campaign_rows,
            key_path=_root_path(config["campaign"]["review_key"]),
            adjudication_threshold=int(
                config["campaign"]["adjudication_threshold_points"]
            ),
        )
        release_observed["labbench2"] = _validate_labbench2(config, errors)
        release_observed["smdd_lite"] = _validate_smdd(config, errors)
        release_observed["reliability"] = _validate_reliability(config, errors)

    return {
        "schema_version": "3.0",
        "ok": not errors,
        "release_mode": release,
        "counts": {
            "agent_dev": len(agent_dev),
            "agent_test": len(sealed_cases),
            "campaign": len(campaign_test or campaign_dev),
            "campaign_dev": len(campaign_dev),
            "campaign_test": len(campaign_test),
        },
        "categories": {
            "agent_dev": _categories(agent_dev),
            "agent_test": _categories(sealed_cases),
            "campaign": _categories(campaign_test or campaign_dev),
            "campaign_dev": _categories(campaign_dev),
            "campaign_test": _categories(campaign_test),
        },
        "profiles": sorted(profiles),
        "external_suites": sorted(suites),
        "release_observed": release_observed,
        "warnings": warnings,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    payload = validate_inventory(release=args.release)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
