"""Benchmark case-governance and paired-reporting regression tests."""

import csv
from pathlib import Path

import pytest

from evaluation.case_review import (
    CHECKLIST_FIELDS,
    export_case_adjudication_template,
    export_case_review,
    import_case_reviews,
    seal_cases,
    validate_case_seal,
)
from evaluation.contracts import (
    BenchmarkCase,
    load_benchmark_cases,
    write_jsonl,
)
from evaluation.reporting import build_summary


ROOT = Path(__file__).resolve().parents[2]
DEV_CASES = ROOT / "evaluation" / "cases" / "agent_dev.v3.jsonl"


def _candidate_cases(path: Path) -> Path:
    rows = []
    for index, case in enumerate(load_benchmark_cases(DEV_CASES)[:2], start=1):
        payload = case.to_dict()
        payload["case_id"] = "SEALED%02d" % index
        payload["split"] = "test"
        payload["fixture"] = {
            "mode": "replay",
            "ids": ["fixture-%02d" % index],
            "digest": ("%064x" % index),
            "as_of": "2026-07-29T00:00:00Z",
        }
        payload["review"] = {
            "status": "seeded",
            "reviewers": [],
            "adjudicator": None,
            "sealed_at": None,
            "notes": "",
        }
        payload["metadata"] = {
            **payload.get("metadata", {}),
            "release_eligible": False,
        }
        rows.append(BenchmarkCase.from_dict(payload).to_dict())
    write_jsonl(path, rows)
    return path


def _complete_review(
    template: Path,
    output: Path,
    reviewer_id: str,
    reject_case: str = "",
) -> None:
    with template.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    for row in rows:
        for field in CHECKLIST_FIELDS:
            row[field] = "yes"
        row["decision"] = "accept"
        row["comments"] = "Independent review completed."
        row["reviewer_id"] = reviewer_id
        if row["case_id"] == reject_case:
            row[CHECKLIST_FIELDS[0]] = "no"
            row["decision"] = "reject"
            row["comments"] = "Prompt requires clarification."
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _complete_adjudication(
    template: Path,
    *,
    adjudicator_id: str,
    rationale: str,
) -> None:
    with template.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    for row in rows:
        row["final_decision"] = "accept"
        row["adjudicator_id"] = adjudicator_id
        row["rationale"] = rationale if row["needs_adjudication"] == "yes" else ""
    with template.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _review_chain(tmp_path: Path, reject_case: str = ""):
    candidates = _candidate_cases(tmp_path / "candidates.jsonl")
    template_a = tmp_path / "review-a-template.csv"
    template_b = tmp_path / "review-b-template.csv"
    export_case_review(candidates, template_a)
    export_case_review(candidates, template_b)
    reviewer_a = tmp_path / "reviewer-a.csv"
    reviewer_b = tmp_path / "reviewer-b.csv"
    _complete_review(template_a, reviewer_a, "expert-a")
    _complete_review(template_b, reviewer_b, "expert-b", reject_case)
    agreement = tmp_path / "agreement.json"
    import_case_reviews(
        reviewer_a,
        reviewer_b,
        candidates,
        agreement,
    )
    adjudication = tmp_path / "adjudication.csv"
    export_case_adjudication_template(agreement, adjudication)
    return candidates, reviewer_a, agreement, adjudication


def test_case_review_seal_binds_every_artifact_and_detects_tampering(tmp_path):
    candidates, reviewer_a, agreement, adjudication = _review_chain(tmp_path)
    _complete_adjudication(
        adjudication,
        adjudicator_id="expert-c",
        rationale="",
    )
    output = tmp_path / "sealed" / "agent_test.v3.jsonl"
    result = seal_cases(
        candidates,
        agreement,
        adjudication,
        output,
        kind="agent",
    )

    assert result["cases"] == 2
    assert oct(output.stat().st_mode & 0o777) == "0o400"
    assert oct(output.with_suffix(".seal.json").stat().st_mode & 0o777) == "0o400"
    sealed = load_benchmark_cases(output)
    assert all(case.review["status"] == "sealed" for case in sealed)
    assert all(case.metadata["release_eligible"] is True for case in sealed)
    observed = validate_case_seal(output, sealed)
    assert observed["case_count"] == 2
    assert observed["reviewers"] == ["expert-a", "expert-b"]
    assert observed["adjudicator"] == "expert-c"

    reviewer_a.write_text(
        reviewer_a.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_case_seal(output, sealed)


def test_case_seal_requires_rationale_and_independent_adjudicator(tmp_path):
    candidates, _, agreement, adjudication = _review_chain(
        tmp_path,
        reject_case="SEALED01",
    )
    _complete_adjudication(
        adjudication,
        adjudicator_id="expert-c",
        rationale="",
    )
    with pytest.raises(ValueError, match="requires an adjudication rationale"):
        seal_cases(
            candidates,
            agreement,
            adjudication,
            tmp_path / "missing-rationale.jsonl",
            kind="agent",
        )

    _complete_adjudication(
        adjudication,
        adjudicator_id="expert-a",
        rationale="Prompt was clarified against the replay fixture.",
    )
    with pytest.raises(ValueError, match="distinct from both reviewers"):
        seal_cases(
            candidates,
            agreement,
            adjudication,
            tmp_path / "same-adjudicator.jsonl",
            kind="agent",
        )


def test_case_level_bootstrap_is_paired_deterministic_and_keeps_failures():
    rows = []
    outcomes = {
        ("CASE1", "direct_llm"): False,
        ("CASE1", "react_tools_all"): True,
        ("CASE2", "direct_llm"): True,
        ("CASE2", "react_tools_all"): True,
    }
    for (case_id, variant), success in outcomes.items():
        rows.append({
            "case_id": case_id,
            "category": "evidence",
            "variant": variant,
            "random_seed": 2026,
            "status": (
                "failed"
                if case_id == "CASE1" and variant == "direct_llm"
                else "completed"
            ),
            "wall_seconds": 1.0,
            "metrics": {
                "completed": success,
                "task_success": success,
                "assertion_score": 1.0 if success else 0.0,
                "tokens": 10,
            },
        })

    first = build_summary(
        rows,
        bootstrap_seed=2026,
        bootstrap_samples=500,
    )
    second = build_summary(
        rows,
        bootstrap_seed=2026,
        bootstrap_samples=500,
    )
    comparison = first["paired_comparisons"][
        "direct_llm__to__react_tools_all"
    ]["metrics"]["task_success"]

    assert first == second
    assert first["attempted_rows"] == 4
    assert first["failed_rows"] == 1
    assert first["by_category"]["evidence"]["overall"]["n"] == 4
    assert comparison["paired_cases"] == 2
    assert comparison["left_mean"] == 0.5
    assert comparison["right_mean"] == 1.0
    assert comparison["difference_right_minus_left"] == 0.5
    assert comparison["ci95"] == [0.0, 1.0]
