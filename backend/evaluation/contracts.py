"""Versioned benchmark contracts, model profiles, and immutable result helpers."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from jsonschema import Draft202012Validator, FormatChecker

from evaluation import SCHEMA_VERSION


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_ROOT = ROOT / "evaluation" / "schemas"
MODEL_PROFILES_PATH = ROOT / "evaluation" / "model_profiles.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


_SENSITIVE_KEYS = {
    "api_key",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
    "access_token",
    "refresh_token",
}


def redact_sensitive(value: Any) -> Any:
    """Recursively redact credential-bearing fields before result persistence."""
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            normalized = str(key).strip().lower().replace("-", "_")
            if (
                normalized in _SENSITIVE_KEYS
                or normalized.endswith("_api_key")
                or normalized.endswith("_access_token")
                or normalized.endswith("_refresh_token")
            ):
                redacted[key] = "[redacted]"
            else:
                redacted[key] = redact_sensitive(item)
        return redacted
    if isinstance(value, list):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, tuple):
        return [redact_sensitive(item) for item in value]
    return value


def payload_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError("%s:%d: %s" % (path, line_number, exc)) from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


@lru_cache(maxsize=8)
def _schema(name: str) -> Dict[str, Any]:
    path = SCHEMA_ROOT / name
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return schema


def validate_payload(payload: Dict[str, Any], schema_name: str) -> None:
    validator = Draft202012Validator(_schema(schema_name), format_checker=FormatChecker())
    failures = []
    for error in sorted(validator.iter_errors(payload), key=lambda item: list(item.path)):
        path = "$"
        for part in error.absolute_path:
            path += "[%d]" % part if isinstance(part, int) else ".%s" % part
        failures.append("%s: %s" % (path, error.message))
    if failures:
        raise ValueError("%s validation failed: %s" % (schema_name, "; ".join(failures)))


@dataclass(frozen=True)
class ModelProfile:
    profile_id: str
    provider: str
    model: str
    base_url: Optional[str] = None
    base_url_env: Optional[str] = None
    api_key_env: Optional[str] = None
    requires_api_key: bool = True
    enabled: bool = True
    parameters: Dict[str, Any] = field(default_factory=dict)
    capabilities: Dict[str, bool] = field(default_factory=dict)
    pricing: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ModelProfile":
        payload = dict(value)
        validate_payload(payload, "model-profile-v3.schema.json")
        return cls(
            profile_id=payload["profile_id"],
            provider=payload["provider"],
            model=payload["model"],
            base_url=payload.get("base_url"),
            base_url_env=payload.get("base_url_env"),
            api_key_env=payload.get("api_key_env"),
            requires_api_key=bool(payload["requires_api_key"]),
            enabled=bool(payload["enabled"]),
            parameters=dict(payload.get("parameters") or {}),
            capabilities=dict(payload.get("capabilities") or {}),
            pricing=dict(payload.get("pricing") or {}),
            metadata=dict(payload.get("metadata") or {}),
            schema_version=payload["schema_version"],
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        validate_payload(payload, "model-profile-v3.schema.json")
        return payload

    def resolved_base_url(self) -> Optional[str]:
        return os.getenv(self.base_url_env) if self.base_url_env and os.getenv(self.base_url_env) else self.base_url

    def resolved_api_key(self) -> Optional[str]:
        return os.getenv(self.api_key_env) if self.api_key_env else None

    def client_options(self) -> Dict[str, Any]:
        api_key = self.resolved_api_key()
        if self.requires_api_key and not api_key:
            raise RuntimeError("Model profile %s requires environment variable %s" % (self.profile_id, self.api_key_env))
        options: Dict[str, Any] = {"api_key": api_key or "local-not-required"}
        if self.resolved_base_url():
            options["base_url"] = self.resolved_base_url()
        if self.parameters.get("timeout_seconds"):
            options["timeout"] = float(self.parameters["timeout_seconds"])
        return options

    def generation_options(self, *, seed: Optional[int] = None) -> Dict[str, Any]:
        allowed = ("temperature", "top_p", "max_tokens")
        values = {key: self.parameters[key] for key in allowed if self.parameters.get(key) is not None}
        requested_seed = seed if seed is not None else self.parameters.get("seed")
        if requested_seed is not None and self.capabilities.get("seed"):
            values["seed"] = int(requested_seed)
        return values

    def request_options(self, *, seed: Optional[int] = None) -> Dict[str, Any]:
        values = self.generation_options(seed=seed)
        thinking = self.parameters.get("thinking")
        if thinking is not None:
            if (
                not isinstance(thinking, dict)
                or thinking.get("type") not in {"enabled", "disabled"}
            ):
                raise ValueError(
                    "Model profile thinking.type must be enabled or disabled"
                )
            values["extra_body"] = {
                "thinking": {"type": str(thinking["type"])}
            }
        return values

    def resolved_pricing(self) -> Dict[str, float]:
        if self.pricing:
            return dict(self.pricing)
        raw_input = os.getenv("DRUGMINER_EVAL_INPUT_USD_PER_1M", "")
        raw_output = os.getenv("DRUGMINER_EVAL_OUTPUT_USD_PER_1M", "")
        if not raw_input or not raw_output:
            return {}
        try:
            return {
                "input_usd_per_million": float(raw_input),
                "output_usd_per_million": float(raw_output),
            }
        except ValueError:
            return {}

    def fingerprint(self) -> str:
        return payload_digest(self.to_dict())

    def run_descriptor(
        self,
        *,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "fingerprint": self.fingerprint(),
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.resolved_base_url(),
            "parameters": self.request_options(seed=seed),
            "pricing": self.resolved_pricing(),
        }


def load_model_profiles(path: Path = MODEL_PROFILES_PATH) -> Tuple[str, Dict[str, ModelProfile]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Model profile catalog schema_version must be %s" % SCHEMA_VERSION)
    profiles = {}
    for item in payload.get("profiles") or []:
        profile = ModelProfile.from_dict(item)
        if profile.profile_id in profiles:
            raise ValueError("Duplicate model profile: %s" % profile.profile_id)
        profiles[profile.profile_id] = profile
    default_profile = payload.get("default_profile")
    if not profiles or default_profile not in profiles:
        raise ValueError("Model profile catalog has no valid default_profile")
    return str(default_profile), profiles


def get_model_profile(profile_id: Optional[str] = None, path: Path = MODEL_PROFILES_PATH) -> ModelProfile:
    default_profile, profiles = load_model_profiles(path)
    selected = profile_id or os.getenv("DRUGMINER_MODEL_PROFILE") or default_profile
    if selected not in profiles:
        raise ValueError("Unknown model profile: %s" % selected)
    profile = profiles[selected]
    if not profile.enabled:
        raise ValueError("Model profile is disabled: %s" % selected)
    return profile


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    suite: str
    split: str
    category: str
    prompt: str
    fixture: Dict[str, Any]
    expected: Dict[str, Any]
    review: Dict[str, Any]
    provenance: Dict[str, Any]
    tags: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "BenchmarkCase":
        payload = dict(value)
        validate_payload(payload, "benchmark-case-v3.schema.json")
        return cls(
            case_id=payload["case_id"],
            suite=payload["suite"],
            split=payload["split"],
            category=payload["category"],
            prompt=payload["prompt"],
            fixture=dict(payload["fixture"]),
            expected=dict(payload["expected"]),
            review=dict(payload["review"]),
            provenance=dict(payload["provenance"]),
            tags=tuple(payload.get("tags") or ()),
            metadata=dict(payload.get("metadata") or {}),
            schema_version=payload["schema_version"],
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["tags"] = list(self.tags)
        validate_payload(payload, "benchmark-case-v3.schema.json")
        return payload

    def input_digest(self) -> str:
        return payload_digest(self.to_dict())

    def runner_case(self) -> Dict[str, Any]:
        value = self.to_dict()
        value.update({
            "prompt_id": self.case_id,
            "expected_tools": list(self.expected.get("tools") or []),
            "required_identifiers": list(self.expected.get("required_identifiers") or []),
        })
        return value


def _split_values(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").replace("|", ";").split(";") if item.strip()]


def legacy_case_to_v3(case: Dict[str, Any], gold: Optional[Dict[str, Any]] = None) -> BenchmarkCase:
    merged = {**case, **(gold or {})}
    case_id = str(merged.get("case_id") or merged.get("prompt_id") or "").strip()
    if not case_id:
        raise ValueError("Legacy benchmark case lacks case_id/prompt_id")
    fixture_id = str(merged.get("fixture_id") or "online")
    fixture_mode = "online" if fixture_id == "online" else "replay"
    review_status = str(merged.get("review_status") or "draft")
    if review_status not in {"draft", "seeded", "reviewed", "adjudicated", "sealed"}:
        review_status = "draft"
    reviewers = _split_values(merged.get("reviewed_by"))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "suite": "drugminer-agent",
        "split": str(merged.get("split") or ("dev" if case_id.startswith("DEV") else "test")),
        "category": str(merged.get("category") or "agent"),
        "prompt": str(merged.get("prompt") or ""),
        "fixture": {
            "mode": fixture_mode,
            "ids": [] if fixture_id == "online" else [fixture_id],
        },
        "expected": {
            "tools": _split_values(merged.get("expected_tools")),
            "required_identifiers": _split_values(merged.get("required_identifiers")),
            "assertions": [{
                "path": "/response",
                "operator": "min_length",
                "value": 40,
                "required": True,
                "weight": 1,
                "description": "Legacy migration smoke assertion; expert outcome gold is still required.",
            }],
        },
        "review": {
            "status": review_status,
            "reviewers": reviewers,
            "adjudicator": None,
            "sealed_at": None,
            "notes": str(merged.get("notes") or ""),
        },
        "provenance": {
            "source": "DrugMiner legacy CSV candidate",
            "source_id": case_id,
            "license": "project-internal",
            "citation": None,
        },
        "tags": ["legacy-candidate"],
        "metadata": {
            "release_eligible": False,
            "migration_warning": "Outcome assertions require expert curation before release.",
        },
    }
    return BenchmarkCase.from_dict(payload)


def load_benchmark_cases(path: Path, gold_path: Optional[Path] = None) -> List[BenchmarkCase]:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        cases = [BenchmarkCase.from_dict(item) for item in load_jsonl(path)]
    else:
        gold = {
            row.get("prompt_id") or row.get("case_id"): row
            for row in load_csv(gold_path)
        } if gold_path and gold_path.exists() else {}
        cases = [
            legacy_case_to_v3(row, gold.get(row.get("prompt_id") or row.get("case_id")))
            for row in load_csv(path)
        ]
    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark case IDs must be unique: %s" % path)
    return cases


@dataclass(frozen=True)
class RunResult:
    payload: Dict[str, Any]

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "RunResult":
        payload = dict(value)
        validate_payload(payload, "run-result-v3.schema.json")
        return cls(payload=payload)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.payload)



def validate_resume_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    benchmark_id: str,
    planned_keys: Iterable[Tuple[str, str, int, int, str]],
    cases_by_id: Dict[str, BenchmarkCase],
    model_profile: ModelProfile,
) -> set:
    """Reject resume files that would mix different experiment definitions."""
    allowed = set(planned_keys)
    seen = set()
    for row in rows:
        key = (
            row["case_id"],
            row["variant"],
            int(row["repeat"]),
            int(row["random_seed"]),
            row["model_profile"]["profile_id"],
        )
        if row["benchmark_id"] != benchmark_id:
            raise ValueError(
                "Resume result uses a different benchmark: %s"
                % row["benchmark_id"]
            )
        if key not in allowed:
            raise ValueError("Resume result is outside the requested matrix: %s" % (key,))
        if key in seen:
            raise ValueError("Resume result contains a duplicate matrix row: %s" % (key,))
        case = cases_by_id.get(row["case_id"])
        if case is None or row["input_digest"] != case.input_digest():
            raise ValueError(
                "Resume result input digest does not match case %s"
                % row["case_id"]
            )
        if row["model_profile"] != model_profile.run_descriptor(
            seed=int(row["random_seed"]),
        ):
            raise ValueError(
                "Resume result model profile does not match the current profile"
            )
        seen.add(key)
    return seen

def make_run_result(
    *,
    benchmark_id: str,
    case: BenchmarkCase,
    variant: str,
    model_profile: ModelProfile,
    repeat: int,
    random_seed: int,
    status: str,
    started_at: str,
    finished_at: str,
    wall_seconds: float,
    response: str,
    trace: Dict[str, Any],
    metrics: Dict[str, Any],
    error: Optional[str] = None,
    artifacts: Optional[List[Dict[str, Any]]] = None,
    warnings: Optional[List[str]] = None,
) -> RunResult:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(uuid.uuid4()),
        "benchmark_id": benchmark_id,
        "case_id": case.case_id,
        "suite": case.suite,
        "split": case.split,
        "category": case.category,
        "variant": variant,
        "model_profile": model_profile.run_descriptor(seed=random_seed),
        "repeat": int(repeat),
        "random_seed": int(random_seed),
        "status": status,
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_seconds": round(float(wall_seconds), 6),
        "input_digest": case.input_digest(),
        "response": response or "",
        "trace": redact_sensitive(trace or {}),
        "metrics": metrics or {},
        "error": error,
        "artifacts": redact_sensitive(artifacts or []),
        "warnings": warnings or [],
    }
    return RunResult.from_dict(payload)


def git_revision() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def software_versions(packages: Iterable[str] = ()) -> Dict[str, str]:
    from importlib import metadata

    versions = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def make_manifest(
    benchmark_id: str,
    benchmark_type: str,
    inputs: Iterable[Path],
    *,
    seed: Optional[int] = None,
    models: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    input_records = []
    for path in inputs:
        resolved = path.resolve()
        input_records.append({
            "path": str(resolved.relative_to(ROOT)) if ROOT in resolved.parents else str(resolved),
            "sha256": sha256_file(resolved),
            "size_bytes": resolved.stat().st_size,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_id": benchmark_id,
        "benchmark_type": benchmark_type,
        "created_at": utc_now(),
        "source_version": git_revision(),
        "random_seed": seed,
        "inputs": input_records,
        "software": software_versions(("numpy", "pandas", "scikit-learn", "rdkit", "xgboost")),
        "models": models or {},
        "environment": {"python_executable": sys.executable, "hostname": platform.node()},
        "warnings": warnings or [],
        "failures": [],
        "outputs": [],
    }


def configured_model(profile_id: Optional[str] = None) -> Dict[str, Any]:
    profile = get_model_profile(profile_id)
    options = profile.client_options()
    return {
        "api_key": options["api_key"],
        "base_url": options.get("base_url"),
        "timeout": options.get("timeout"),
        "model": profile.model,
        "profile_id": profile.profile_id,
        "profile": profile,
        "parameters": profile.request_options(),
    }


def estimate_token_cost(usage: Dict[str, Any], profile: Optional[ModelProfile] = None) -> Optional[float]:
    if profile and profile.pricing:
        input_rate = profile.pricing.get("input_usd_per_million")
        output_rate = profile.pricing.get("output_usd_per_million")
    else:
        try:
            input_rate = float(os.getenv("DRUGMINER_EVAL_INPUT_USD_PER_1M", ""))
            output_rate = float(os.getenv("DRUGMINER_EVAL_OUTPUT_USD_PER_1M", ""))
        except ValueError:
            return None
    if input_rate is None or output_rate is None:
        return None
    return round(
        (
            int(usage.get("prompt_tokens") or 0) * float(input_rate)
            + int(usage.get("completion_tokens") or 0) * float(output_rate)
        )
        / 1_000_000,
        8,
    )


def prepare_jsonl_output(path: Path, *, resume: bool, overwrite: bool) -> List[Dict[str, Any]]:
    if resume and overwrite:
        raise ValueError("resume and overwrite are mutually exclusive")
    if not path.exists():
        return []
    if overwrite:
        path.unlink()
        return []
    if resume:
        return load_jsonl(path)
    raise FileExistsError("Result file already exists; use --resume or --overwrite: %s" % path)
