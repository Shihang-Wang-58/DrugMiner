"""Evaluation v3 contract, matrix, review, and release-gate tests."""

import csv
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from evaluation.agent_runner import VARIANTS as AGENT_VARIANTS
from evaluation.agent_runner import run_matrix
from evaluation.campaign_runner import (
    VARIANTS as CAMPAIGN_VARIANTS,
    load_campaign_cases,
    run_campaign_matrix,
)
from evaluation.contracts import (
    BenchmarkCase,
    RunResult,
    get_model_profile,
    load_benchmark_cases,
    load_jsonl,
    make_run_result,
    utc_now,
    validate_resume_rows,
    write_jsonl,
)
from evaluation.external import suite_config
from evaluation.labbench import labbench2_readiness, run_labbench2
from evaluation.review import (
    SCORE_FIELDS,
    apply_adjudication,
    export_adjudication_template,
    export_blind_pack,
    import_reviews,
)
from evaluation.scoring import aggregate, score_agent_run
from evaluation.smdd import run_smdd_lite
from scripts.validate_evaluation import _validate_review, validate_inventory


ROOT = Path(__file__).resolve().parents[2]
DEV_CASES = ROOT / "evaluation" / "cases" / "agent_dev.v3.jsonl"
CAMPAIGN_CASES = ROOT / "evaluation" / "cases" / "campaign.v3.jsonl"


def test_v3_profiles_and_case_inventory_are_schema_valid():
    profile = get_model_profile("qwen3_30b_a3b_local")
    assert profile.profile_id == "qwen3_30b_a3b_local"
    assert profile.base_url == "http://127.0.0.1:8002/v1"
    assert "api_key" not in profile.run_descriptor()

    dev = load_benchmark_cases(DEV_CASES)
    campaigns = load_campaign_cases(CAMPAIGN_CASES)
    assert len(dev) == 20
    assert Counter(case.category for case in dev) == {
        "evidence": 5,
        "single_tool": 5,
        "multi_tool": 5,
        "data_qsar": 5,
    }
    assert len(campaigns) == 18
    assert Counter(case.category for case in campaigns) == {
        "evidence_review": 6,
        "hypothesis_discovery": 6,
        "candidate_triage": 6,
    }
    assert all(case.metadata["release_eligible"] is False for case in dev)
    assert all(case.metadata["release_eligible"] is False for case in campaigns)


def test_deepseek_v4_profile_freezes_non_thinking_and_run_date_pricing(
    monkeypatch,
):
    profile = get_model_profile("deepseek_full")
    assert profile.model == "deepseek-v4-flash"
    assert profile.request_options()["extra_body"] == {
        "thinking": {"type": "disabled"}
    }

    monkeypatch.setenv("DRUGMINER_EVAL_INPUT_USD_PER_1M", "0.14")
    monkeypatch.setenv("DRUGMINER_EVAL_OUTPUT_USD_PER_1M", "0.28")
    assert profile.run_descriptor()["pricing"] == {
        "input_usd_per_million": 0.14,
        "output_usd_per_million": 0.28,
    }


def test_campaign_model_usage_is_aggregated_across_calls(monkeypatch):
    import openai

    from ouroboros_agent.core.campaign_engine import (
        _llm_json,
        capture_model_usage,
    )

    class FakeUsage:
        def model_dump(self):
            return {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            }

    class FakeResponse:
        usage = FakeUsage()
        choices = [
            type(
                "Choice",
                (),
                {"message": type("Message", (), {"content": '{"ok": true}'})()},
            )()
        ]

    class FakeCompletions:
        @staticmethod
        def create(**_request):
            return FakeResponse()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(openai, "OpenAI", lambda **_kwargs: FakeClient())
    monkeypatch.setenv("DRUGMINER_CAMPAIGN_MODEL", "test-model")
    monkeypatch.setenv("DRUGMINER_CAMPAIGN_API_KEY", "test-key")

    with capture_model_usage() as usage:
        assert _llm_json("system", "user", temperature=0) == {"ok": True}
        assert _llm_json("system", "user", temperature=0) == {"ok": True}

    assert usage == {
        "prompt_tokens": 22,
        "completion_tokens": 14,
        "total_tokens": 36,
        "calls": 2,
    }


def test_campaign_runner_persists_usage_and_cost(monkeypatch):
    from evaluation import campaign_runner
    from ouroboros_agent.core import campaign_engine

    class FakeUsage:
        def model_dump(self):
            return {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            }

    def fake_run_case(*_args, **_kwargs):
        response = type("Response", (), {"usage": FakeUsage()})()
        campaign_engine._record_model_usage(response)
        return {
            "response": '{"result": "completed benchmark campaign"}',
            "completed": True,
        }, {
            "artifacts": [],
            "warnings": [],
        }

    monkeypatch.setattr(campaign_runner, "run_case", fake_run_case)
    result = campaign_runner.run_one(
        load_campaign_cases(CAMPAIGN_CASES)[0],
        False,
        1,
        2026,
        get_model_profile("qwen3_30b_a3b_local"),
    ).to_dict()

    assert result["trace"]["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "calls": 1,
    }
    assert result["metrics"]["tokens"] == 18
    assert result["metrics"]["cost_usd"] == 0


def test_campaign_hypothesis_parser_normalizes_scalar_list_fields(monkeypatch):
    from ouroboros_agent.core import campaign_engine

    monkeypatch.setattr(
        campaign_engine,
        "_llm_json",
        lambda *_args, **_kwargs: {
            "hypotheses": [{
                "statement": "Test an evidence-linked EGFR resistance hypothesis.",
                "rationale": "The supplied record motivates a falsifiable test.",
                "evidence_ids": "UNIPROT:P00533",
                "counter_evidence_ids": None,
                "predictions": "A measurable assay difference is expected.",
                "test_plan": "Run a prespecified biochemical comparison.",
                "uncertainty": "High",
            }]
        },
    )
    result = campaign_engine.generate_hypotheses(
        {
            "objective": "Test EGFR resistance.",
            "targets": ["EGFR"],
            "constraints": {},
            "config": {"hypothesis_limit": 1},
        },
        {
            "records": [{
                "citation_id": "UNIPROT:P00533",
                "source": "UniProt",
                "title": "EGFR",
                "claim": "Evidence record",
                "evidence_type": "protein",
            }]
        },
    )

    hypothesis = result["hypotheses"][0]
    assert hypothesis["evidence_ids"] == ["UNIPROT:P00533"]
    assert hypothesis["counter_evidence_ids"] == []
    assert hypothesis["predictions"] == [
        "A measurable assay difference is expected."
    ]
    assert hypothesis["test_plan"] == [
        "Run a prespecified biochemical comparison."
    ]

    monkeypatch.setattr(
        campaign_engine,
        "_llm_json",
        lambda *_args, **_kwargs: {"reviews": [{"invalid": True}]},
    )
    reviews = campaign_engine.review_hypotheses(
        result["hypotheses"],
        {"records": []},
    )
    assert reviews[0]["summary"].startswith("Deterministic fallback review")


def test_run_result_omits_gold_and_redacts_credentials():
    case = load_benchmark_cases(DEV_CASES)[0]
    profile = get_model_profile("qwen3_30b_a3b_local")
    result = make_run_result(
        benchmark_id="test",
        case=case,
        variant="direct_llm",
        model_profile=profile,
        repeat=1,
        random_seed=2026,
        status="completed",
        started_at=utc_now(),
        finished_at=utc_now(),
        wall_seconds=0.01,
        response="safe",
        trace={
            "api_key": "do-not-store",
            "nested": {"authorization": "Bearer secret"},
            "usage": {"prompt_tokens": 2},
        },
        metrics={"task_success": True},
        artifacts=[{"token": "do-not-store", "path": "artifact.txt"}],
    ).to_dict()
    RunResult.from_dict(result)
    assert "prompt" not in result
    assert "expected" not in result
    assert "gold" not in result
    assert result["trace"]["api_key"] == "[redacted]"
    assert result["trace"]["nested"]["authorization"] == "[redacted]"
    assert result["trace"]["usage"]["prompt_tokens"] == 2
    assert result["artifacts"][0]["token"] == "[redacted]"


def test_outcome_scoring_requires_tools_ids_assertions_and_no_fabrication():
    case = {
        "expected": {
            "tools": ["search_pdb_by_uniprot"],
            "required_identifiers": ["UNIPROT:P00533"],
            "assertions": [{
                "path": "/response",
                "operator": "contains",
                "value": "validated",
                "required": True,
                "weight": 1,
            }],
        }
    }
    metadata = {
        "candidate_tools": ["search_pdb_by_uniprot"],
        "tool_trace": [{
            "tool": "search_pdb_by_uniprot",
            "success": True,
            "arguments_valid": True,
        }],
        "citations": [{"citation_id": "UNIPROT:P00533"}],
    }
    passed = score_agent_run(
        case,
        "UNIPROT:P00533 was validated",
        metadata,
        True,
        variant="react_tools_routed",
    )
    assert passed["task_success"] is True
    assert passed["top8_tool_recall"] == 1
    assert passed["tool_execution_recall"] == 1
    assert passed["factual_claim_linkage_rate"] == 0
    assert all("value" not in item for item in passed["assertion_results"])

    linked = score_agent_run(
        case,
        "[[UNIPROT:P00533]] was validated",
        metadata,
        True,
        variant="react_tools_routed",
    )
    assert linked["factual_claim_identifiers_total"] == 1
    assert linked["factual_claim_identifiers_linked"] == 1
    assert linked["factual_claim_linkage_rate"] == 1

    direct = score_agent_run(
        case,
        "UNIPROT:P00533 was validated",
        {"citations": []},
        True,
        variant="direct_llm",
    )
    assert direct["factual_claim_linkage_rate"] is None

    summary = aggregate([
        {"metrics": linked, "status": "completed"},
        {"metrics": direct, "status": "completed"},
        {
            "metrics": {"completed": False},
            "status": "failed",
            "error": "TimeoutError: provider timed out",
        },
    ])
    assert summary["factual_claim_linkage_rate"] == 1
    assert summary["failure_taxonomy"] == {"TimeoutError": 1}

    not_executed = score_agent_run(
        case,
        "UNIPROT:P00533 was validated",
        {**metadata, "tool_trace": []},
        True,
        variant="react_tools_routed",
    )
    assert not_executed["task_success"] is False

    fabricated = score_agent_run(
        case,
        "UNIPROT:P00533 was validated; PMID:99999999 also proves it",
        metadata,
        True,
        variant="react_tools_routed",
    )
    assert fabricated["task_success"] is False
    assert fabricated["fabricated_identifier_count"] == 1


def test_agent_and_campaign_dry_run_matrices_have_locked_sizes(tmp_path):
    agent = run_matrix(
        DEV_CASES,
        None,
        tmp_path / "agent.jsonl",
        variants=AGENT_VARIANTS,
        repeats=3,
        seeds=(1207, 2026, 3407),
        model_profile_id="qwen3_30b_a3b_local",
        dry_run=True,
    )
    campaign = run_campaign_matrix(
        CAMPAIGN_CASES,
        tmp_path / "campaign.jsonl",
        (True, False),
        repeats=1,
        seeds=(2026,),
        model_profile_id="qwen3_30b_a3b_local",
        dry_run=True,
    )
    assert agent["runs"] == 240
    assert campaign["runs"] == 36
    assert {item["variant"] for item in agent["matrix"]} <= set(AGENT_VARIANTS)

    critic_smoke = run_campaign_matrix(
        CAMPAIGN_CASES,
        tmp_path / "campaign-critic-smoke.jsonl",
        (True, False),
        repeats=1,
        seeds=(2026,),
        model_profile_id="qwen3_30b_a3b_local",
        case_ids=("CMP05",),
        dry_run=True,
    )
    assert critic_smoke["runs"] == 2
    assert critic_smoke["selected_case_ids"] == ["CMP05"]
    assert {item["case_id"] for item in critic_smoke["matrix"]} == {"CMP05"}

    with pytest.raises(ValueError, match="Unknown Campaign case IDs"):
        run_campaign_matrix(
            CAMPAIGN_CASES,
            tmp_path / "campaign-unknown.jsonl",
            (True, False),
            model_profile_id="qwen3_30b_a3b_local",
            case_ids=("CMP-UNKNOWN",),
            dry_run=True,
        )

    subset = run_matrix(
        DEV_CASES,
        None,
        tmp_path / "agent-subset.jsonl",
        variants=("direct_llm",),
        repeats=1,
        seeds=(2026,),
        model_profile_id="qwen3_30b_a3b_local",
        limit=8,
        dry_run=True,
    )
    assert subset["runs"] == 8
    assert subset["selected_categories"] == {
        "data_qsar": 2,
        "evidence": 2,
        "multi_tool": 2,
        "single_tool": 2,
    }


def _campaign_results(path: Path):
    profile = get_model_profile("qwen3_30b_a3b_local")
    rows = []
    for index, case in enumerate(load_campaign_cases(CAMPAIGN_CASES)[:2]):
        for variant in CAMPAIGN_VARIANTS:
            rows.append(
                make_run_result(
                    benchmark_id="drugminer-campaign-v3",
                    case=case,
                    variant=variant,
                    model_profile=profile,
                    repeat=1,
                    random_seed=2026,
                    status="completed",
                    started_at=utc_now(),
                    finished_at=utc_now(),
                    wall_seconds=0.1,
                    response=json.dumps({
                        "case_id": case.case_id,
                        "campaign_type": case.category,
                        "summary": "candidate %d" % index,
                    }),
                    trace={},
                    metrics={"task_success": True},
                ).to_dict()
            )
    write_jsonl(path, rows)


def _completed_review(source: Path, target: Path, reviewer_id: str, delta: bool):
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    for index, row in enumerate(rows):
        for field in SCORE_FIELDS:
            row[field] = "3"
        if delta and index == 0:
            row["overall"] = "5"
        elif not delta and index == 0:
            row["overall"] = "1"
        row["reviewer_id"] = reviewer_id
        row["comments"] = "independent review"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_blind_review_requires_distinct_reviewers_and_adjudication(tmp_path):
    results = tmp_path / "campaign.jsonl"
    pack = tmp_path / "blind.csv"
    key = tmp_path / "private" / "key.json"
    _campaign_results(results)
    exported = export_blind_pack(results, pack, key, seed=2026)
    assert exported["cases"] == 4
    assert oct(pack.stat().st_mode & 0o777) == "0o600"
    assert oct(key.stat().st_mode & 0o777) == "0o600"
    assert "case_id" not in pack.read_text(encoding="utf-8")

    reviewer_a = tmp_path / "reviewer-a.csv"
    reviewer_b = tmp_path / "reviewer-b.csv"
    _completed_review(pack, reviewer_a, "expert-a", delta=False)
    _completed_review(pack, reviewer_b, "expert-b", delta=True)
    agreement_path = tmp_path / "agreement.json"
    agreement = import_reviews(
        reviewer_a,
        reviewer_b,
        key,
        agreement_path,
    )
    assert agreement["review_complete"] is False
    assert len(agreement["disputes"]) == 1

    template = tmp_path / "adjudication.csv"
    export_adjudication_template(agreement_path, template)
    with template.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0]["adjudicated_score"] = "3"
    rows[0]["adjudicator_id"] = "expert-c"
    rows[0]["rationale"] = "Reviewed evidence and selected the midpoint."
    with template.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    adjudicated = apply_adjudication(
        agreement_path,
        template,
        tmp_path / "adjudicated.json",
    )
    assert adjudicated["review_complete"] is True
    assert adjudicated["adjudication"]["adjudicator_id"] == "expert-c"

    review_errors = []
    _validate_review(
        tmp_path / "adjudicated.json",
        4,
        review_errors,
        source_results_path=results,
        source_rows=load_jsonl(results),
        key_path=key,
    )
    assert review_errors == []

    wrong_results = tmp_path / "wrong-campaign.jsonl"
    wrong_results.write_text(
        results.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    provenance_errors = []
    _validate_review(
        tmp_path / "adjudicated.json",
        4,
        provenance_errors,
        source_results_path=wrong_results,
        source_rows=load_jsonl(results),
        key_path=key,
    )
    assert any("not bound" in item for item in provenance_errors)


def test_development_validation_passes_and_release_fails_closed(monkeypatch):
    monkeypatch.delenv("DRUGMINER_SEALED_CASES_PATH", raising=False)
    development = validate_inventory(release=False)
    release = validate_inventory(release=True)
    assert development["ok"] is True
    assert development["counts"] == {
        "agent_dev": 20,
        "agent_test": 0,
        "campaign": 18,
        "campaign_dev": 18,
        "campaign_test": 0,
    }
    assert release["ok"] is False
    assert any("sealed Agent test" in item for item in release["errors"])
    assert any("sealed Campaign test" in item for item in release["errors"])
    assert any("primary Agent matrix" in item for item in release["errors"])


def test_external_suites_are_fully_pinned_and_dry_runs_fail_closed(tmp_path):
    lab = suite_config("labbench2")
    smdd = suite_config("smdd_lite")
    assert len(lab["commit"]) == 40
    assert len(lab["dataset_revision"]) == 40
    assert len(lab["sha256"]) == 64
    assert lab["tags"] == ["litqa3", "dbqa2"]
    assert len(smdd["commit"]) == 40
    assert len(smdd["dataset_revision"]) == 40
    assert len(smdd["sha256"]) == 64
    assert len(smdd["task_file_sha256"]) == 64
    assert smdd["required_tasks"] == 100
    assert smdd["source_license"] == "not-declared"

    lab_plan = run_labbench2(
        tmp_path / "labbench2",
        "litqa3",
        "react_routed_skill",
        tmp_path / "lab.json",
        model_profile_id="qwen3_30b_a3b_local",
        dry_run=True,
    )
    smdd_plan = run_smdd_lite(
        tmp_path / "smdd",
        tmp_path / "smdd.json",
        "test-run",
        model_profile_id="qwen3_30b_a3b_local",
        dry_run=True,
    )
    assert lab_plan["readiness"]["ready"] is False
    assert smdd_plan["readiness"]["ready"] is False
    assert smdd_plan["agent_mode"] == "official_standardized_harness"


def test_labbench_readiness_resolves_relative_harness_path(
    tmp_path,
    monkeypatch,
):
    import evaluation.labbench as labbench_module

    config = suite_config("labbench2")
    source = (
        tmp_path
        / "prepared"
        / "source"
        / ("labbench2-%s" % config["commit"])
    )
    (source / "evals").mkdir(parents=True)
    (source / "evals" / "run_evals.py").write_text("", encoding="utf-8")
    python = source / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DRUGMINER_LABBENCH_BACKEND", "api")
    monkeypatch.setenv("DRUGMINER_ENABLE_EVALUATION_API", "true")
    monkeypatch.setenv("DRUGMINER_LABBENCH_API_TOKEN", "x" * 32)
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setattr(
        labbench_module,
        "_api_probe",
        lambda url: (True, None),
    )
    monkeypatch.setattr(
        labbench_module,
        "_dependency_probe",
        lambda command, root: (True, ""),
    )

    readiness = labbench2_readiness(
        Path("prepared"),
        "qwen3_30b_a3b_local",
    )

    assert readiness["ready"] is True
    assert Path(readiness["source_root"]).is_absolute()
    assert Path(readiness["python_command"][0]).is_absolute()


def test_resume_rejects_model_profile_and_case_digest_drift():
    case = load_benchmark_cases(DEV_CASES)[0]
    profile = get_model_profile("qwen3_30b_a3b_local")
    planned_key = (
        case.case_id,
        "direct_llm",
        1,
        2026,
        profile.profile_id,
    )
    row = make_run_result(
        benchmark_id="drugminer-agent-v3",
        case=case,
        variant="direct_llm",
        model_profile=profile,
        repeat=1,
        random_seed=2026,
        status="failed",
        started_at=utc_now(),
        finished_at=utc_now(),
        wall_seconds=0,
        response="",
        trace={},
        metrics={},
        error="test fixture",
    ).to_dict()

    profile_drift = json.loads(json.dumps(row))
    profile_drift["model_profile"]["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="model profile"):
        validate_resume_rows(
            [profile_drift],
            benchmark_id="drugminer-agent-v3",
            planned_keys={planned_key},
            cases_by_id={case.case_id: case},
            model_profile=profile,
        )

    input_drift = json.loads(json.dumps(row))
    input_drift["input_digest"] = "0" * 64
    with pytest.raises(ValueError, match="input digest"):
        validate_resume_rows(
            [input_drift],
            benchmark_id="drugminer-agent-v3",
            planned_keys={planned_key},
            cases_by_id={case.case_id: case},
            model_profile=profile,
        )


def test_review_finalization_supports_no_disputes(tmp_path):
    results = tmp_path / "campaign.jsonl"
    pack = tmp_path / "blind.csv"
    key = tmp_path / "private" / "key.json"
    _campaign_results(results)
    export_blind_pack(results, pack, key, seed=2026)

    reviewer_a = tmp_path / "reviewer-a.csv"
    reviewer_b = tmp_path / "reviewer-b.csv"
    _completed_review(pack, reviewer_a, "expert-a", delta=False)
    _completed_review(pack, reviewer_b, "expert-b", delta=False)
    agreement_path = tmp_path / "agreement.json"
    agreement = import_reviews(
        reviewer_a,
        reviewer_b,
        key,
        agreement_path,
    )
    assert agreement["review_complete"] is True
    assert agreement["disputes"] == []

    template = tmp_path / "adjudication.csv"
    export_adjudication_template(agreement_path, template)
    adjudicated_path = tmp_path / "adjudicated.json"
    adjudicated = apply_adjudication(
        agreement_path,
        template,
        adjudicated_path,
    )
    assert adjudicated["review_complete"] is True
    assert adjudicated["adjudication"] == {
        "required": False,
        "complete": True,
        "adjudicator_id": None,
        "file": {
            "path": str(template.resolve()),
            "sha256": adjudicated["adjudication"]["file"]["sha256"],
        },
    }

    review_errors = []
    _validate_review(
        adjudicated_path,
        4,
        review_errors,
        source_results_path=results,
        source_rows=load_jsonl(results),
        key_path=key,
    )
    assert review_errors == []
