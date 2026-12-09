"""Evaluate Campaigns through the persisted state machine and explicit review gates."""

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from evaluation.contracts import (
    MODEL_PROFILES_PATH,
    BenchmarkCase,
    ModelProfile,
    RunResult,
    estimate_token_cost,
    get_model_profile,
    load_benchmark_cases,
    load_csv,
    make_manifest,
    make_run_result,
    prepare_jsonl_output,
    sha256_file,
    utc_now,
    validate_resume_rows,
    write_jsonl,
)
from evaluation.scoring import score_agent_run


VARIANTS = ("campaign_critic_enabled", "campaign_critic_disabled")


def _values(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(";") if item.strip()]


def _legacy_campaign_case(row: Dict[str, Any]) -> BenchmarkCase:
    review_policy = str(row.get("review_policy") or "strict")
    assertions = [
        {
            "path": "/response",
            "operator": "min_length",
            "value": 100,
            "required": True,
            "weight": 1,
            "description": "Campaign dossier must contain substantive persisted output.",
        },
        {
            "path": "/metadata/persisted/run_status",
            "operator": "equals",
            "value": "complete",
            "required": True,
            "weight": 2,
            "description": "Persisted run must reach the terminal complete state.",
        },
        {
            "path": "/metadata/persisted/stages",
            "operator": "contains",
            "value": "verifying",
            "required": True,
            "weight": 1,
            "description": "Verification output must be persisted.",
        },
    ]
    if review_policy == "strict":
        assertions.append({
            "path": "/metadata/persisted/decision_count",
            "operator": "gte",
            "value": 1,
            "required": True,
            "weight": 1,
            "description": "Strict campaigns must pass an explicit persisted review decision.",
        })
    payload = {
        "schema_version": "3.0",
        "case_id": str(row["case_id"]),
        "suite": "drugminer-campaign",
        "split": "test",
        "category": str(row["campaign_type"]),
        "prompt": str(row["objective"]),
        "fixture": {"mode": "online", "ids": []},
        "expected": {
            "tools": [],
            "required_identifiers": [],
            "assertions": assertions,
        },
        "review": {
            "status": str(row.get("review_status") or "draft"),
            "reviewers": [],
            "adjudicator": None,
            "sealed_at": None,
            "notes": "",
        },
        "provenance": {
            "source": "DrugMiner Campaign candidate inventory",
            "source_id": str(row["case_id"]),
            "license": "project-internal",
            "citation": None,
        },
        "tags": ["campaign", "legacy-candidate"],
        "metadata": {
            "release_eligible": False,
            "campaign": {
                "title": str(row["title"]),
                "campaign_type": str(row["campaign_type"]),
                "disease": str(row.get("disease") or ""),
                "targets": _values(row.get("targets")),
                "candidate_smiles": _values(row.get("candidate_smiles")),
                "hypothesis_limit": int(row.get("hypothesis_limit") or 3),
                "review_policy": review_policy,
            },
        },
    }
    return BenchmarkCase.from_dict(payload)


def load_campaign_cases(path: Path) -> List[BenchmarkCase]:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        cases = load_benchmark_cases(path)
    else:
        cases = [_legacy_campaign_case(row) for row in load_csv(path)]
    for case in cases:
        if not isinstance(case.metadata.get("campaign"), dict):
            raise ValueError("Campaign case %s lacks metadata.campaign" % case.case_id)
    return cases


@contextmanager
def _campaign_model_environment(profile: ModelProfile, seed: int):
    client = profile.client_options()
    sampling = profile.request_options(seed=seed)
    values = {
        "DRUGMINER_CAMPAIGN_MODEL": profile.model,
        "DRUGMINER_CAMPAIGN_BASE_URL": client.get("base_url"),
        "DRUGMINER_CAMPAIGN_API_KEY": client.get("api_key"),
        "DRUGMINER_CAMPAIGN_TIMEOUT": client.get("timeout"),
        "DRUGMINER_CAMPAIGN_TEMPERATURE": sampling.get("temperature"),
        "DRUGMINER_CAMPAIGN_TOP_P": sampling.get("top_p"),
        "DRUGMINER_CAMPAIGN_SEED": sampling.get("seed"),
        "DRUGMINER_CAMPAIGN_EXTRA_BODY": (
            json.dumps(sampling["extra_body"], sort_keys=True)
            if sampling.get("extra_body")
            else None
        ),
    }
    previous = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _evaluation_user() -> Dict[str, Any]:
    from ouroboros_agent.core.auth import create_user, get_user_by_email

    email = "benchmark@drugminer.local"
    user = get_user_by_email(email)
    if user:
        return user
    return create_user(email, "Evaluation-only-password-2026!", name="DrugMiner Benchmark")


def _stage_map(detail: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        str(item["stage"]): item.get("output") or {}
        for item in detail.get("stages") or []
    }


def run_case(
    case: BenchmarkCase,
    ai_reviewer_enabled: bool,
    profile: ModelProfile,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from ouroboros_agent.core.campaign_engine import advance_campaign_task
    from ouroboros_agent.core.campaign_store import (
        campaign_detail,
        create_campaign,
        create_run,
        get_run,
        record_decision,
        update_run,
    )
    from ouroboros_agent.core.job_manager import JobStatus, JobType, job_manager

    user = _evaluation_user()
    spec = dict(case.metadata["campaign"])
    campaign = create_campaign(
        user["id"],
        spec["title"],
        case.prompt,
        disease=spec.get("disease") or None,
        targets=list(spec.get("targets") or []),
        constraints={"candidate_smiles": list(spec.get("candidate_smiles") or [])},
        config={
            "campaign_type": spec["campaign_type"],
            "hypothesis_limit": int(spec.get("hypothesis_limit") or 3),
            "review_policy": spec.get("review_policy") or "strict",
            "ai_reviewer_enabled": bool(ai_reviewer_enabled),
            "max_tool_calls": 20,
            "max_revision_rounds": 1,
            "revision_count": 0,
        },
    )
    run = create_run(
        campaign["id"],
        user["id"],
        profile.model,
        {
            **campaign["config"],
            "ai_reviewer_enabled": bool(ai_reviewer_enabled),
        },
    )
    job = job_manager.create_job(
        JobType.RESEARCH_CAMPAIGN.value,
        details={"campaign_id": campaign["id"], "run_id": run["id"], "evaluation": True},
        user_id=user["id"],
        queue_name="cpu",
        max_retries=0,
        timeout_seconds=3600,
        enforce_quota=False,
    )

    review_gates = []
    with _campaign_model_environment(profile, seed):
        for _ in range(4):
            result = advance_campaign_task(job.id, {"run_id": run["id"]})
            if result.get("status") != "waiting_for_review":
                break
            current = get_run(run["id"])
            stage = current["current_stage"]
            review_gates.append(stage)
            record_decision(
                campaign["id"],
                run["id"],
                user["id"],
                stage,
                "approve",
                "Approved by deterministic benchmark review policy.",
            )
            next_stage = "evidence" if stage == "scope_review" else "executing"
            update_run(run["id"], status="pending", stage=next_stage)
        else:
            raise RuntimeError("Campaign exceeded the evaluation review-gate limit")

    final_run = get_run(run["id"])
    completed = final_run["status"] == "complete"
    if completed:
        job_manager.update_job(
            job.id,
            status=JobStatus.COMPLETED.value,
            progress=100,
            error=None,
        )
    else:
        job_manager.update_job(
            job.id,
            status=JobStatus.FAILED.value,
            error=final_run.get("error") or "Campaign did not complete",
        )
    detail = campaign_detail(campaign["id"], user["id"]) or {}
    stages = _stage_map(detail)
    plan = stages.get("plan_review") or {}
    evidence = stages.get("evidence") or {}
    execution = stages.get("executing") or {}
    tool_trace = []
    for item in execution.get("actions") or []:
        result_payload = (
            item.get("result")
            if isinstance(item.get("result"), dict)
            else {}
        )
        error_text = str(item.get("error") or "")
        tool_trace.append({
            "tool": item.get("tool"),
            "success": bool(item.get("ok")),
            "arguments_valid": bool(
                result_payload.get("error_code")
                != "invalid_tool_arguments"
                and not error_text.startswith("Missing arguments")
                and not error_text.startswith("Invalid arguments")
            ),
        })
    citations = [
        {
            key: item.get(key)
            for key in ("citation_id", "title", "url", "source")
        }
        for item in evidence.get("records") or []
        if item.get("citation_id")
    ]
    response_payload = {
        "case_id": case.case_id,
        "campaign_type": spec["campaign_type"],
        "stage_outputs": {
            key: stages[key]
            for key in (
                "scoping",
                "evidence",
                "synthesis",
                "hypotheses",
                "ranking",
                "plan_review",
                "executing",
                "candidate_triage",
                "verifying",
            )
            if key in stages
        },
        "hypotheses": detail.get("hypotheses") or [],
        "reviews": detail.get("reviews") or [],
    }
    metadata = {
        "candidate_tools": [
            item.get("tool")
            for item in plan.get("actions") or []
            if item.get("tool")
        ],
        "tool_trace": tool_trace,
        "citations": citations,
        "artifacts": list((stages.get("verifying") or {}).get("artifacts") or []),
        "warnings": list(evidence.get("warnings") or []),
        "persisted": {
            "campaign_id": campaign["id"],
            "run_id": run["id"],
            "job_id": job.id,
            "run_status": final_run["status"],
            "current_stage": final_run["current_stage"],
            "stages": sorted(stages),
            "review_gates": review_gates,
            "decision_count": len(detail.get("decisions") or []),
        },
    }
    return {
        "response": json.dumps(response_payload, ensure_ascii=False, indent=2),
        "completed": completed,
    }, metadata


def run_one(
    case: BenchmarkCase,
    reviewer_enabled: bool,
    repeat: int,
    seed: int,
    profile: ModelProfile,
) -> RunResult:
    started_at = utc_now()
    started = time.monotonic()
    error = None
    output: Dict[str, Any] = {"response": "", "completed": False}
    metadata: Dict[str, Any] = {}
    usage: Dict[str, int] = {}
    try:
        from ouroboros_agent.core.campaign_engine import capture_model_usage

        with capture_model_usage() as usage:
            output, metadata = run_case(
                case,
                reviewer_enabled,
                profile,
                seed,
            )
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
    metadata["usage"] = dict(usage)
    cost_usd = estimate_token_cost(usage, profile)
    metadata["estimated_cost_usd"] = cost_usd
    completed = bool(output.get("completed"))
    variant = "campaign_critic_enabled" if reviewer_enabled else "campaign_critic_disabled"
    metrics = score_agent_run(
        case.runner_case(),
        output.get("response") or "",
        metadata,
        completed,
        variant=variant,
    )
    metrics.update({
        "tokens": int(usage.get("total_tokens") or 0),
        "cost_usd": cost_usd,
    })
    return make_run_result(
        benchmark_id="drugminer-campaign-v3",
        case=case,
        variant=variant,
        model_profile=profile,
        repeat=repeat,
        random_seed=seed,
        status="completed" if completed else "failed",
        started_at=started_at,
        finished_at=utc_now(),
        wall_seconds=time.monotonic() - started,
        response=output.get("response") or "",
        trace=metadata,
        metrics=metrics,
        error=error,
        artifacts=list(metadata.get("artifacts") or []),
        warnings=[str(item) for item in metadata.get("warnings") or []],
    )


def _configure_database(path: Path) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(str(path.parent), 0o700)
    os.environ["DRUGMINER_DB_PATH"] = str(path)


def run_campaign_matrix(
    cases_path: Path,
    output_path: Path,
    reviewer_modes: Iterable[bool],
    repeats: int = 1,
    limit: int = 0,
    dry_run: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    *,
    model_profile_id: Optional[str] = None,
    seeds: Iterable[int] = (2026,),
    database_path: Optional[Path] = None,
    case_ids: Iterable[str] = (),
) -> Dict[str, Any]:
    cases = load_campaign_cases(cases_path)
    if limit < 0:
        raise ValueError("limit cannot be negative")
    selected_case_ids = [str(item).strip() for item in case_ids if str(item).strip()]
    if limit and selected_case_ids:
        raise ValueError("limit and case_ids are mutually exclusive")
    if len(selected_case_ids) != len(set(selected_case_ids)):
        raise ValueError("Campaign case_ids must be unique")
    if selected_case_ids:
        available = {case.case_id: case for case in cases}
        missing = [item for item in selected_case_ids if item not in available]
        if missing:
            raise ValueError(
                "Unknown Campaign case IDs: %s" % ", ".join(missing)
            )
        cases = [available[item] for item in selected_case_ids]
    if limit:
        cases = cases[:limit]
    modes = list(reviewer_modes)
    if not modes:
        raise ValueError("At least one Campaign reviewer mode is required")
    seed_values = list(seeds)
    if not seed_values:
        raise ValueError("At least one random seed is required")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    profile = get_model_profile(model_profile_id)
    matrix = [
        {
            "case_id": case.case_id,
            "reviewer_enabled": reviewer,
            "repeat": repeat,
            "seed": seed_values[(repeat - 1) % len(seed_values)],
        }
        for case in cases
        for reviewer in modes
        for repeat in range(1, repeats + 1)
    ]
    if dry_run:
        return {
            "schema_version": "3.0",
            "dry_run": True,
            "runs": len(matrix),
            "profile": profile.run_descriptor(seed=seed_values[0]),
            "random_seeds": seed_values,
            "selected_case_ids": [case.case_id for case in cases],
            "matrix": matrix[:20],
        }

    runtime_db = database_path or output_path.parent / "campaign-runtime.sqlite3"
    _configure_database(runtime_db)
    existing = prepare_jsonl_output(
        output_path,
        resume=resume,
        overwrite=overwrite,
    )
    validated_existing = [
        RunResult.from_dict(row).to_dict()
        for row in existing
    ]
    cases_by_id = {case.case_id: case for case in cases}
    planned_keys = {
        (
            item["case_id"],
            (
                "campaign_critic_enabled"
                if item["reviewer_enabled"]
                else "campaign_critic_disabled"
            ),
            item["repeat"],
            item["seed"],
            profile.profile_id,
        )
        for item in matrix
    }
    completed_keys = validate_resume_rows(
        validated_existing,
        benchmark_id="drugminer-campaign-v3",
        planned_keys=planned_keys,
        cases_by_id=cases_by_id,
        model_profile=profile,
    )
    rows = list(validated_existing)
    for item in matrix:
        variant = "campaign_critic_enabled" if item["reviewer_enabled"] else "campaign_critic_disabled"
        key = (
            item["case_id"],
            variant,
            item["repeat"],
            item["seed"],
            profile.profile_id,
        )
        if key in completed_keys:
            continue
        random.seed(item["seed"])
        row = run_one(
            cases_by_id[item["case_id"]],
            item["reviewer_enabled"],
            item["repeat"],
            item["seed"],
            profile,
        ).to_dict()
        write_jsonl(output_path, [row], append=True)
        rows.append(row)

    manifest = make_manifest(
        "drugminer-campaign-v3",
        "campaign",
        [cases_path, MODEL_PROFILES_PATH],
        seed=seed_values[0],
        models={
            "profile": profile.run_descriptor(seed=seed_values[0]),
            "run_descriptors_by_seed": {
                str(item): profile.run_descriptor(seed=item)
                for item in seed_values
            },
            "variants": [
                "campaign_critic_enabled" if mode else "campaign_critic_disabled"
                for mode in modes
            ],
        },
    )
    manifest["random_seeds"] = seed_values
    manifest["selected_case_ids"] = [case.case_id for case in cases]
    manifest["runtime_database"] = {
        "path": str(runtime_db),
        "sha256": sha256_file(runtime_db),
    }
    manifest["outputs"] = [{
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "rows": len(rows),
    }]
    output_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "schema_version": "3.0",
        "dry_run": False,
        "runs": len(rows),
        "new_runs": len(rows) - len(existing),
        "output": str(output_path),
        "runtime_database": str(runtime_db),
        "failures": sum(row["status"] == "failed" for row in rows),
    }
