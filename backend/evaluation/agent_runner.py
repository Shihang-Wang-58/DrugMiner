"""Run the versioned Agent ablation matrix and retain every failed run."""

from collections import Counter
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from evaluation.contracts import (
    MODEL_PROFILES_PATH,
    BenchmarkCase,
    ModelProfile,
    RunResult,
    estimate_token_cost,
    get_model_profile,
    load_benchmark_cases,
    make_manifest,
    make_run_result,
    prepare_jsonl_output,
    sha256_file,
    utc_now,
    validate_resume_rows,
    write_jsonl,
)
from evaluation.scoring import score_agent_run


VARIANTS = (
    "direct_llm",
    "react_tools_all",
    "react_tools_routed",
    "react_routed_skill",
)
CATEGORY_SKILLS = {
    "evidence": "literature_review",
    "single_tool": "none",
    "multi_tool": "target_landscape",
    "data_qsar": "dataset_qc",
}



def select_stratified_cases(
    cases: Iterable[BenchmarkCase],
    limit: Optional[int],
) -> List[BenchmarkCase]:
    """Select a deterministic category-balanced prefix for subset runs."""
    items = list(cases)
    if not limit or limit >= len(items):
        return items
    if limit < 0:
        raise ValueError("limit cannot be negative")
    categories = sorted({case.category for case in items})
    if not categories:
        return []
    per_category, remainder = divmod(limit, len(categories))
    selected = set()
    for index, category in enumerate(categories):
        quota = per_category + (1 if index < remainder else 0)
        category_cases = [case for case in items if case.category == category]
        selected.update(case.case_id for case in category_cases[:quota])
    if len(selected) < limit:
        for case in items:
            if case.case_id not in selected:
                selected.add(case.case_id)
            if len(selected) == limit:
                break
    return [case for case in items if case.case_id in selected]


def _direct_llm(
    prompt: str,
    profile: ModelProfile,
    seed: int,
) -> Dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(**profile.client_options())
    request = {
        "model": profile.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer as a conservative computational drug-discovery assistant. "
                    "Do not invent source identifiers."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        **profile.request_options(seed=seed),
    }
    response = client.chat.completions.create(**request)
    usage = (
        response.usage.model_dump()
        if getattr(response, "usage", None) and hasattr(response.usage, "model_dump")
        else {}
    )
    return {
        "response": response.choices[0].message.content or "",
        "metadata": {
            "candidate_tools": [],
            "tool_trace": [],
            "citations": [],
            "artifacts": [],
            "warnings": [],
            "usage": {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "calls": 1,
            },
            "model": profile.model,
            "model_profile_id": profile.profile_id,
            "sampling": profile.request_options(seed=seed),
        },
    }


def _react(
    prompt: str,
    category: str,
    variant: str,
    profile: ModelProfile,
    seed: int,
) -> Dict[str, Any]:
    from ouroboros_agent.agent.react_agent import ReActAgent

    if variant == "react_tools_all":
        skill = "none"
        tool_strategy = "all"
    elif variant == "react_tools_routed":
        skill = "none"
        tool_strategy = "routed"
    elif variant == "react_routed_skill":
        skill = CATEGORY_SKILLS.get(category, "none")
        tool_strategy = "routed"
    else:
        raise ValueError("Unknown ReAct variant: %s" % variant)

    sampling = profile.request_options(seed=seed)
    client = profile.client_options()
    agent = ReActAgent(
        api_key=client["api_key"],
        base_url=client.get("base_url"),
        model=profile.model,
        language="en",
        temperature=float(sampling.get("temperature", 0)),
        top_p=float(sampling.get("top_p", 1)),
        seed=sampling.get("seed"),
        max_tokens=sampling.get("max_tokens"),
        request_timeout=client.get("timeout"),
        extra_body=sampling.get("extra_body"),
        skill=skill,
        tool_strategy=tool_strategy,
        evaluation_mode=True,
    )
    response = agent.chat(prompt)
    metadata = agent.get_last_run_metadata()
    metadata["model_profile_id"] = profile.profile_id
    metadata["sampling"] = sampling
    return {"response": response, "metadata": metadata}


def run_one(
    case: BenchmarkCase,
    variant: str,
    repeat: int,
    seed: int,
    profile: ModelProfile,
) -> RunResult:
    started_at = utc_now()
    started = time.monotonic()
    completed = False
    error = None
    output: Dict[str, Any] = {"response": "", "metadata": {}}
    try:
        if variant == "direct_llm":
            output = _direct_llm(case.prompt, profile, seed)
        elif variant in VARIANTS:
            output = _react(case.prompt, case.category, variant, profile, seed)
        else:
            raise ValueError("Unknown variant: %s" % variant)
        completed = True
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)

    metadata = output.get("metadata") or {}
    usage = metadata.get("usage") or {}
    cost_usd = metadata.get("estimated_cost_usd")
    if cost_usd is None:
        cost_usd = estimate_token_cost(usage, profile)
        metadata["estimated_cost_usd"] = cost_usd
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
        benchmark_id="drugminer-agent-v3",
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


def _profile_with_temperature(profile: ModelProfile, temperature: Optional[float]) -> ModelProfile:
    if temperature is None:
        return profile
    parameters = dict(profile.parameters)
    parameters["temperature"] = float(temperature)
    return replace(profile, parameters=parameters)


def run_matrix(
    cases_path: Path,
    gold_path: Optional[Path],
    output_path: Path,
    *,
    variants: Iterable[str],
    repeats: int,
    seeds: Iterable[int],
    temperature: Optional[float] = None,
    model_profile_id: Optional[str] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    resume: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    cases = select_stratified_cases(
        load_benchmark_cases(cases_path, gold_path),
        limit,
    )
    selected_variants = list(variants)
    if not selected_variants:
        raise ValueError("At least one Agent variant is required")
    unknown = sorted(set(selected_variants) - set(VARIANTS))
    if unknown:
        raise ValueError("Unknown variants: %s" % ", ".join(unknown))
    seed_values = list(seeds)
    if not seed_values:
        raise ValueError("At least one random seed is required")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    profile = _profile_with_temperature(
        get_model_profile(model_profile_id),
        temperature,
    )
    matrix = [
        {
            "case_id": case.case_id,
            "variant": variant,
            "repeat": repeat,
            "seed": seed_values[(repeat - 1) % len(seed_values)],
            "model_profile_id": profile.profile_id,
        }
        for case in cases
        for variant in selected_variants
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
            "selected_categories": dict(
                sorted(Counter(case.category for case in cases).items())
            ),
            "matrix": matrix[:20],
        }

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
            item["variant"],
            item["repeat"],
            item["seed"],
            item["model_profile_id"],
        )
        for item in matrix
    }
    completed_keys = validate_resume_rows(
        validated_existing,
        benchmark_id="drugminer-agent-v3",
        planned_keys=planned_keys,
        cases_by_id=cases_by_id,
        model_profile=profile,
    )
    rows = list(validated_existing)
    for item in matrix:
        key = (
            item["case_id"],
            item["variant"],
            item["repeat"],
            item["seed"],
            item["model_profile_id"],
        )
        if key in completed_keys:
            continue
        random.seed(item["seed"])
        result = run_one(
            cases_by_id[item["case_id"]],
            item["variant"],
            item["repeat"],
            item["seed"],
            profile,
        )
        row = result.to_dict()
        write_jsonl(output_path, [row], append=True)
        rows.append(row)

    manifest = make_manifest(
        "drugminer-agent-v3",
        "agent",
        [path for path in (cases_path, gold_path, MODEL_PROFILES_PATH) if path],
        seed=seed_values[0],
        models={
            "profile": profile.run_descriptor(seed=seed_values[0]),
            "run_descriptors_by_seed": {
                str(item): profile.run_descriptor(seed=item)
                for item in seed_values
            },
            "variants": selected_variants,
        },
    )
    manifest["random_seeds"] = seed_values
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
        "failures": sum(row["status"] == "failed" for row in rows),
    }
