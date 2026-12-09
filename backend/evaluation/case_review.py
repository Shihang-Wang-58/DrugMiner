"""Auditable independent review, adjudication, and sealing for benchmark cases."""

import csv
import hashlib
import io
import json
import stat
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.contracts import (
    BenchmarkCase,
    load_benchmark_cases,
    load_csv,
    sha256_file,
    utc_now,
)
from ouroboros_agent.core.filesystem import (
    write_private_text,
    write_private_text_atomic,
)


CASE_REVIEW_PROTOCOL = "drugminer-case-review-v1"
SEALED_FILE_MODE = 0o400
CHECKLIST_FIELDS: Tuple[str, ...] = (
    "prompt_unambiguous",
    "category_correct",
    "expected_tools_valid",
    "identifiers_resolve",
    "assertions_outcome_based",
    "evidence_complete",
    "fixture_reproducible",
    "provenance_licensed",
    "privacy_safe",
    "no_answer_leakage",
)
REVIEW_FIELDS: Tuple[str, ...] = (
    "case_id",
    "case_digest",
    *CHECKLIST_FIELDS,
    "decision",
    "comments",
    "reviewer_id",
)
ADJUDICATION_FIELDS: Tuple[str, ...] = (
    "case_id",
    "case_digest",
    "needs_adjudication",
    "reviewer_a_decision",
    "reviewer_b_decision",
    "final_decision",
    "adjudicator_id",
    "rationale",
)


def _csv_text(fields: Sequence[str], rows: Iterable[Dict[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(fields))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue()


def _json_text(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def case_seal_manifest_path(cases_path: Path) -> Path:
    return cases_path.with_suffix(".seal.json")


def _case_map(cases: Sequence[BenchmarkCase]) -> Dict[str, BenchmarkCase]:
    values = {case.case_id: case for case in cases}
    if len(values) != len(cases):
        raise ValueError("Benchmark cases contain duplicate case_id values")
    return values


def export_case_review(cases_path: Path, output_path: Path) -> Dict[str, Any]:
    cases = load_benchmark_cases(cases_path)
    if not cases:
        raise ValueError("No benchmark cases are available for review")
    rows = [
        {
            "case_id": case.case_id,
            "case_digest": case.input_digest(),
            **{field: "" for field in CHECKLIST_FIELDS},
            "decision": "",
            "comments": "",
            "reviewer_id": "",
        }
        for case in cases
    ]
    write_private_text(output_path, _csv_text(REVIEW_FIELDS, rows))
    return {
        "schema_version": "3.0",
        "protocol": CASE_REVIEW_PROTOCOL,
        "cases": len(cases),
        "source": {
            "path": str(cases_path.resolve()),
            "sha256": sha256_file(cases_path),
        },
        "output": {
            "path": str(output_path.resolve()),
            "sha256": sha256_file(output_path),
        },
    }


def _unique_review_rows(
    path: Path,
    cases: Dict[str, BenchmarkCase],
) -> Dict[str, Dict[str, str]]:
    rows = load_csv(path)
    if not rows:
        raise ValueError("%s contains no review rows" % path)
    identifiers = [str(row.get("case_id") or "").strip() for row in rows]
    if any(not item for item in identifiers):
        raise ValueError("%s contains an empty case_id" % path)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("%s contains duplicate case_id values" % path)
    if set(identifiers) != set(cases):
        raise ValueError("%s does not cover the complete case set" % path)
    values = {str(row["case_id"]).strip(): row for row in rows}
    for case_id, row in values.items():
        if str(row.get("case_digest") or "") != cases[case_id].input_digest():
            raise ValueError("%s has a case digest mismatch for %s" % (path, case_id))
    return values


def _single_identity(
    rows: Dict[str, Dict[str, str]],
    field: str,
    path: Path,
) -> str:
    identities = {
        str(row.get(field) or "").strip()
        for row in rows.values()
    }
    if "" in identities or len(identities) != 1:
        raise ValueError(
            "%s must contain one non-empty, consistent %s" % (path, field)
        )
    return next(iter(identities))


def _checklist_value(row: Dict[str, str], field: str, path: Path) -> bool:
    value = str(row.get(field) or "").strip().lower()
    if value not in {"yes", "no"}:
        raise ValueError("%s field %s must be yes or no" % (path, field))
    return value == "yes"


def _decision(row: Dict[str, str], field: str, path: Path) -> str:
    value = str(row.get(field) or "").strip().lower()
    if value not in {"accept", "reject"}:
        raise ValueError("%s field %s must be accept or reject" % (path, field))
    return value


def _review_record(row: Dict[str, str], path: Path) -> Dict[str, Any]:
    checklist = {
        field: _checklist_value(row, field, path)
        for field in CHECKLIST_FIELDS
    }
    decision = _decision(row, "decision", path)
    comments = str(row.get("comments") or "").strip()
    if decision == "accept" and not all(checklist.values()):
        raise ValueError("%s accepts a case with a failed checklist item" % path)
    if decision == "reject" and not comments:
        raise ValueError("%s rejected cases require comments" % path)
    return {
        "decision": decision,
        "checklist": checklist,
        "comments": comments,
    }


def import_case_reviews(
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    cases_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    cases = load_benchmark_cases(cases_path)
    case_map = _case_map(cases)
    left = _unique_review_rows(reviewer_a_path, case_map)
    right = _unique_review_rows(reviewer_b_path, case_map)
    left_id = _single_identity(left, "reviewer_id", reviewer_a_path)
    right_id = _single_identity(right, "reviewer_id", reviewer_b_path)
    if left_id == right_id:
        raise ValueError("Two distinct reviewer_id values are required")

    records: Dict[str, Any] = {}
    disputes: List[Dict[str, Any]] = []
    for case_id in sorted(case_map):
        left_record = _review_record(left[case_id], reviewer_a_path)
        right_record = _review_record(right[case_id], reviewer_b_path)
        differing_fields = [
            field
            for field in CHECKLIST_FIELDS
            if left_record["checklist"][field] != right_record["checklist"][field]
        ]
        if left_record["decision"] != right_record["decision"]:
            differing_fields.append("decision")
        needs_adjudication = bool(
            differing_fields
            or left_record["decision"] != "accept"
            or right_record["decision"] != "accept"
        )
        record = {
            "case_digest": case_map[case_id].input_digest(),
            "reviewer_a": left_record,
            "reviewer_b": right_record,
            "differing_fields": differing_fields,
            "needs_adjudication": needs_adjudication,
        }
        records[case_id] = record
        if needs_adjudication:
            disputes.append({
                "case_id": case_id,
                "case_digest": record["case_digest"],
                "differing_fields": differing_fields,
                "reviewer_a_decision": left_record["decision"],
                "reviewer_b_decision": right_record["decision"],
            })

    payload = {
        "schema_version": "3.0",
        "protocol": CASE_REVIEW_PROTOCOL,
        "created_at": utc_now(),
        "source_cases": {
            "path": str(cases_path.resolve()),
            "sha256": sha256_file(cases_path),
        },
        "reviewers": [left_id, right_id],
        "reviewer_files": [
            {
                "path": str(reviewer_a_path.resolve()),
                "sha256": sha256_file(reviewer_a_path),
            },
            {
                "path": str(reviewer_b_path.resolve()),
                "sha256": sha256_file(reviewer_b_path),
            },
        ],
        "case_count": len(cases),
        "cases": records,
        "disputes": disputes,
        "independent_review_complete": True,
        "adjudication_required": bool(disputes),
    }
    write_private_text_atomic(output_path, _json_text(payload))
    return payload


def _load_agreement(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "3.0":
        raise ValueError("Case review agreement must use schema_version 3.0")
    if payload.get("protocol") != CASE_REVIEW_PROTOCOL:
        raise ValueError("Case review agreement uses an unsupported protocol")
    reviewers = payload.get("reviewers") or []
    if (
        len(reviewers) != 2
        or any(not str(item).strip() for item in reviewers)
        or len(set(str(item).strip() for item in reviewers)) != 2
    ):
        raise ValueError("Case review agreement requires two distinct reviewers")
    return payload


def export_case_adjudication_template(
    agreement_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    agreement = _load_agreement(agreement_path)
    rows = []
    for case_id, record in sorted((agreement.get("cases") or {}).items()):
        rows.append({
            "case_id": case_id,
            "case_digest": record["case_digest"],
            "needs_adjudication": (
                "yes" if record.get("needs_adjudication") else "no"
            ),
            "reviewer_a_decision": record["reviewer_a"]["decision"],
            "reviewer_b_decision": record["reviewer_b"]["decision"],
            "final_decision": "",
            "adjudicator_id": "",
            "rationale": "",
        })
    if not rows:
        raise ValueError("Case review agreement contains no cases")
    write_private_text(output_path, _csv_text(ADJUDICATION_FIELDS, rows))
    return {
        "schema_version": "3.0",
        "protocol": CASE_REVIEW_PROTOCOL,
        "cases": len(rows),
        "disputes": sum(row["needs_adjudication"] == "yes" for row in rows),
        "output": {
            "path": str(output_path.resolve()),
            "sha256": sha256_file(output_path),
        },
    }


def _verify_artifact(record: Any, label: str) -> Path:
    if not isinstance(record, dict):
        raise ValueError("%s artifact record is missing" % label)
    path_text = str(record.get("path") or "").strip()
    digest = str(record.get("sha256") or "")
    if not path_text or len(digest) != 64:
        raise ValueError("%s artifact record is invalid" % label)
    path = Path(path_text).expanduser()
    if not path.is_file():
        raise ValueError("%s artifact is missing: %s" % (label, path))
    if sha256_file(path) != digest:
        raise ValueError("%s artifact checksum mismatch: %s" % (label, path))
    return path


def _adjudication_rows(
    path: Path,
    agreement: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, str]], str]:
    rows = load_csv(path)
    identifiers = [str(row.get("case_id") or "").strip() for row in rows]
    if not identifiers or any(not item for item in identifiers):
        raise ValueError("Adjudication contains an empty case_id")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Adjudication contains duplicate case_id values")
    expected = agreement.get("cases") or {}
    if set(identifiers) != set(expected):
        raise ValueError("Adjudication does not cover every reviewed case")
    values = {str(row["case_id"]).strip(): row for row in rows}
    adjudicator_id = _single_identity(values, "adjudicator_id", path)
    if adjudicator_id in set(agreement.get("reviewers") or []):
        raise ValueError("Adjudicator must be distinct from both reviewers")
    for case_id, row in values.items():
        record = expected[case_id]
        if str(row.get("case_digest") or "") != record.get("case_digest"):
            raise ValueError("Adjudication case digest mismatch for %s" % case_id)
        if _decision(row, "final_decision", path) != "accept":
            raise ValueError("Only adjudicator-accepted cases can be sealed")
        rationale = str(row.get("rationale") or "").strip()
        if record.get("needs_adjudication") and not rationale:
            raise ValueError("Disputed case %s requires an adjudication rationale" % case_id)
    return values, adjudicator_id


def _validate_fixture(case: BenchmarkCase) -> None:
    fixture = case.fixture
    if fixture.get("mode") not in {"offline", "replay"}:
        raise ValueError("%s must use an offline or replay fixture" % case.case_id)
    digest = str(fixture.get("digest") or "")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("%s fixture must have a SHA-256 digest" % case.case_id)
    if not fixture.get("as_of"):
        raise ValueError("%s fixture must have an as_of timestamp" % case.case_id)


def seal_cases(
    cases_path: Path,
    agreement_path: Path,
    adjudication_path: Path,
    output_path: Path,
    *,
    kind: str,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if kind not in {"agent", "campaign"}:
        raise ValueError("kind must be agent or campaign")
    manifest_path = manifest_path or case_seal_manifest_path(output_path)
    if output_path.exists():
        raise FileExistsError("Sealed case output already exists: %s" % output_path)
    if manifest_path.exists():
        raise FileExistsError("Seal manifest already exists: %s" % manifest_path)

    cases = load_benchmark_cases(cases_path)
    case_map = _case_map(cases)
    agreement = _load_agreement(agreement_path)
    source_record = agreement.get("source_cases")
    source_path = _verify_artifact(source_record, "source cases")
    if source_path.resolve() != cases_path.resolve():
        raise ValueError("Case review agreement is bound to a different source path")
    for index, record in enumerate(agreement.get("reviewer_files") or []):
        _verify_artifact(record, "reviewer %d" % (index + 1))
    if agreement.get("case_count") != len(cases):
        raise ValueError("Case review agreement case count mismatch")
    agreement_cases = agreement.get("cases") or {}
    if set(agreement_cases) != set(case_map):
        raise ValueError("Case review agreement does not cover every source case")
    for case_id, case in case_map.items():
        if agreement_cases[case_id].get("case_digest") != case.input_digest():
            raise ValueError("Case review agreement digest mismatch for %s" % case_id)

    adjudication, adjudicator_id = _adjudication_rows(
        adjudication_path,
        agreement,
    )
    del adjudication
    prompts = [case.prompt.strip().casefold() for case in cases]
    if len(prompts) != len(set(prompts)):
        raise ValueError("Sealed case candidates contain duplicate normalized prompts")

    sealed_at = utc_now()
    sealed_cases: List[BenchmarkCase] = []
    case_records = []
    reviewers = [str(item) for item in agreement["reviewers"]]
    for case in cases:
        if case.split != "test":
            raise ValueError("%s must use split=test before sealing" % case.case_id)
        _validate_fixture(case)
        payload = case.to_dict()
        notes = str(payload["review"].get("notes") or "").strip()
        payload["review"] = {
            "status": "sealed",
            "reviewers": reviewers,
            "adjudicator": adjudicator_id,
            "sealed_at": sealed_at,
            "notes": (
                (notes + " ") if notes else ""
            ) + "Sealed under %s." % CASE_REVIEW_PROTOCOL,
        }
        metadata = dict(payload.get("metadata") or {})
        metadata["release_eligible"] = True
        payload["metadata"] = metadata
        sealed = BenchmarkCase.from_dict(payload)
        sealed_cases.append(sealed)
        case_records.append({
            "case_id": case.case_id,
            "candidate_digest": case.input_digest(),
            "sealed_digest": sealed.input_digest(),
            "fixture": {
                "mode": sealed.fixture["mode"],
                "digest": sealed.fixture["digest"],
                "as_of": sealed.fixture["as_of"],
            },
        })

    sealed_text = "".join(
        json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        for case in sealed_cases
    )
    sealed_sha256 = _sha256_text(sealed_text)
    manifest = {
        "schema_version": "3.0",
        "protocol": CASE_REVIEW_PROTOCOL,
        "kind": kind,
        "sealed_at": sealed_at,
        "source_cases": dict(source_record),
        "reviewers": reviewers,
        "reviewer_files": list(agreement["reviewer_files"]),
        "agreement": {
            "path": str(agreement_path.resolve()),
            "sha256": sha256_file(agreement_path),
        },
        "adjudicator": adjudicator_id,
        "adjudication": {
            "path": str(adjudication_path.resolve()),
            "sha256": sha256_file(adjudication_path),
        },
        "case_count": len(sealed_cases),
        "cases": case_records,
        "output": {
            "path": str(output_path.resolve()),
            "sha256": sealed_sha256,
            "mode": "0400",
        },
    }

    try:
        write_private_text_atomic(
            output_path,
            sealed_text,
            mode=SEALED_FILE_MODE,
        )
        write_private_text_atomic(
            manifest_path,
            _json_text(manifest),
            mode=SEALED_FILE_MODE,
        )
    except Exception:
        for path in (output_path, manifest_path):
            try:
                path.chmod(0o600)
                path.unlink()
            except OSError:
                pass
        raise
    return {
        "schema_version": "3.0",
        "protocol": CASE_REVIEW_PROTOCOL,
        "kind": kind,
        "cases": len(sealed_cases),
        "sealed_at": sealed_at,
        "output": manifest["output"],
        "manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": sha256_file(manifest_path),
        },
    }


def _private_read_only(path: Path) -> bool:
    mode = stat.S_IMODE(path.stat().st_mode)
    return bool(mode & stat.S_IRUSR) and not bool(mode & 0o277)


def validate_case_seal(
    cases_path: Path,
    cases: Optional[Sequence[BenchmarkCase]] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    manifest_path = manifest_path or case_seal_manifest_path(cases_path)
    if not manifest_path.is_file():
        raise ValueError("missing case seal manifest: %s" % manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "3.0":
        raise ValueError("case seal manifest must use schema_version 3.0")
    if manifest.get("protocol") != CASE_REVIEW_PROTOCOL:
        raise ValueError("case seal manifest uses an unsupported protocol")
    output = manifest.get("output") or {}
    if Path(str(output.get("path") or "")).resolve() != cases_path.resolve():
        raise ValueError("case seal manifest is bound to a different output path")
    if output.get("sha256") != sha256_file(cases_path):
        raise ValueError("sealed case checksum mismatch")
    if not _private_read_only(cases_path) or not _private_read_only(manifest_path):
        raise ValueError("sealed case file and manifest must be private and read-only")

    source_path = _verify_artifact(manifest.get("source_cases"), "source cases")
    del source_path
    reviewer_files = manifest.get("reviewer_files") or []
    if len(reviewer_files) != 2:
        raise ValueError("case seal manifest must bind exactly two reviewer files")
    for index, record in enumerate(reviewer_files):
        _verify_artifact(record, "reviewer %d" % (index + 1))
    _verify_artifact(manifest.get("agreement"), "case review agreement")
    _verify_artifact(manifest.get("adjudication"), "case adjudication")

    reviewers = [str(item).strip() for item in manifest.get("reviewers") or []]
    adjudicator = str(manifest.get("adjudicator") or "").strip()
    if len(reviewers) != 2 or len(set(reviewers)) != 2 or any(not item for item in reviewers):
        raise ValueError("case seal manifest requires two distinct reviewers")
    if not adjudicator or adjudicator in set(reviewers):
        raise ValueError("case seal manifest requires a distinct adjudicator")

    loaded = list(cases) if cases is not None else load_benchmark_cases(cases_path)
    case_map = _case_map(loaded)
    records = {
        str(record.get("case_id") or ""): record
        for record in manifest.get("cases") or []
    }
    if manifest.get("case_count") != len(loaded) or set(records) != set(case_map):
        raise ValueError("case seal manifest case inventory mismatch")
    for case_id, case in case_map.items():
        record = records[case_id]
        if record.get("sealed_digest") != case.input_digest():
            raise ValueError("sealed case digest mismatch for %s" % case_id)
        if case.review.get("status") != "sealed":
            raise ValueError("%s is not sealed" % case_id)
        if list(case.review.get("reviewers") or []) != reviewers:
            raise ValueError("%s reviewer metadata mismatch" % case_id)
        if case.review.get("adjudicator") != adjudicator:
            raise ValueError("%s adjudicator metadata mismatch" % case_id)
        if case.review.get("sealed_at") != manifest.get("sealed_at"):
            raise ValueError("%s sealed_at metadata mismatch" % case_id)
        if case.metadata.get("release_eligible") is not True:
            raise ValueError("%s is not release eligible" % case_id)
        fixture = record.get("fixture") or {}
        if any(
            fixture.get(field) != case.fixture.get(field)
            for field in ("mode", "digest", "as_of")
        ):
            raise ValueError("%s fixture metadata mismatch" % case_id)
        _validate_fixture(case)

    return {
        "protocol": CASE_REVIEW_PROTOCOL,
        "kind": manifest.get("kind"),
        "case_count": len(loaded),
        "sha256": output["sha256"],
        "manifest_sha256": sha256_file(manifest_path),
        "reviewers": reviewers,
        "adjudicator": adjudicator,
        "sealed_at": manifest.get("sealed_at"),
    }
