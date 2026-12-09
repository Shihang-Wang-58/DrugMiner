"""LABBench2 AgentRunner backed by a running DrugMiner or local imports."""

import asyncio
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


VARIANTS = (
    "direct_llm",
    "react_tools_all",
    "react_tools_routed",
    "react_routed_skill",
)
_TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}
_MAX_INJECTED_FILE_BYTES = 2 * 1024 * 1024


@dataclass
class DrugMinerResponse:
    text: str
    raw_output: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    usage: Optional[Dict[str, int]] = None


class DrugMinerRunner:
    """Official LABBench2 protocol adapter for the DrugMiner system."""

    def __init__(self):
        self.backend = os.getenv(
            "DRUGMINER_LABBENCH_BACKEND",
            "api",
        ).strip().lower()
        if self.backend not in {"api", "inprocess"}:
            raise ValueError(
                "DRUGMINER_LABBENCH_BACKEND must be api or inprocess"
            )
        self.profile_id = os.getenv(
            "DRUGMINER_MODEL_PROFILE",
            "deepseek_full",
        )
        self.variant = os.getenv(
            "DRUGMINER_LABBENCH_VARIANT",
            "react_routed_skill",
        )
        if self.variant not in VARIANTS:
            raise ValueError(
                "DRUGMINER_LABBENCH_VARIANT must be one of: %s"
                % ", ".join(VARIANTS)
            )
        self.seed = int(os.getenv("DRUGMINER_LABBENCH_SEED", "2026"))
        self.api_url = os.getenv(
            "DRUGMINER_LABBENCH_API_URL",
            "http://127.0.0.1:8001",
        ).rstrip("/")
        self.api_token = os.getenv("DRUGMINER_LABBENCH_API_TOKEN")
        self.timeout = float(
            os.getenv("DRUGMINER_LABBENCH_API_TIMEOUT", "600")
        )
        if self.backend == "api" and not self.api_token:
            raise ValueError(
                "DRUGMINER_LABBENCH_API_TOKEN is required for API mode"
            )
        self._uploaded: Dict[str, Path] = {}

    async def upload_files(
        self,
        files: List[Path],
        gcs_prefix: Optional[str] = None,
    ) -> Dict[str, str]:
        del gcs_prefix
        refs = {}
        for path in files:
            resolved = path.resolve()
            if not resolved.is_file():
                raise ValueError(
                    "LABBench2 input is not a regular file: %s" % path
                )
            self._uploaded[str(resolved)] = resolved
            refs[str(path)] = str(resolved)
        return refs

    def _question_with_files(
        self,
        question: str,
        file_refs: Optional[Dict[str, str]],
    ) -> str:
        if not file_refs:
            return question
        sections = []
        for display_name, reference in sorted(file_refs.items()):
            path = Path(reference).resolve()
            if str(path) not in self._uploaded:
                raise ValueError("Unrecognized LABBench2 file reference")
            if path.suffix.lower() not in _TEXT_SUFFIXES:
                raise ValueError(
                    "DrugMinerRunner supports text injection only; use --mode "
                    "inject or add a reviewed binary-file adapter"
                )
            if path.stat().st_size > _MAX_INJECTED_FILE_BYTES:
                raise ValueError(
                    "LABBench2 input exceeds the 2 MiB injection limit"
                )
            sections.append(
                "## %s\n\n%s"
                % (
                    Path(display_name).name,
                    path.read_text(encoding="utf-8"),
                )
            )
        return (
            question
            + "\n\nFiles:\n\n"
            + "\n\n".join(sections)
        )

    @staticmethod
    def _usage(metadata: Dict[str, Any]) -> Dict[str, int]:
        raw_usage = metadata.get("usage") or {}
        return {
            "requests": int(raw_usage.get("calls") or 1),
            "input_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "output_tokens": int(raw_usage.get("completion_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
        }

    def _execute_api_sync(self, question: str) -> DrugMinerResponse:
        payload = json.dumps({
            "message": question,
            "variant": self.variant,
            "category": "evidence",
            "model_profile_id": self.profile_id,
            "seed": self.seed,
        }).encode("utf-8")
        request = urllib.request.Request(
            self.api_url + "/agent/evaluate",
            data=payload,
            headers={
                "X-DrugMiner-Evaluation-Token": str(self.api_token),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                observed = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                "DrugMiner evaluation API returned HTTP %d" % exc.code
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "DrugMiner evaluation API is unavailable"
            ) from exc
        metadata = dict(observed.get("metadata") or {})
        return DrugMinerResponse(
            text=str(observed.get("response") or ""),
            raw_output={
                "backend": "api",
                "variant": self.variant,
                "model_profile_id": self.profile_id,
            },
            metadata={
                "backend": "api",
                "variant": self.variant,
                "model_profile_id": self.profile_id,
            },
            usage=self._usage(metadata),
        )

    def _execute_inprocess_sync(self, question: str) -> DrugMinerResponse:
        from evaluation.agent_runner import _direct_llm, _react
        from evaluation.contracts import get_model_profile

        profile = get_model_profile(self.profile_id)
        if self.variant == "direct_llm":
            output = _direct_llm(question, profile, self.seed)
        else:
            output = _react(
                question,
                "evidence",
                self.variant,
                profile,
                self.seed,
            )
        metadata = dict(output.get("metadata") or {})
        return DrugMinerResponse(
            text=str(output.get("response") or ""),
            raw_output={
                "backend": "inprocess",
                "variant": self.variant,
                "model_profile_id": self.profile_id,
            },
            metadata={
                "backend": "inprocess",
                "variant": self.variant,
                "model_profile_id": self.profile_id,
            },
            usage=self._usage(metadata),
        )

    async def execute(
        self,
        question: str,
        file_refs: Optional[Dict[str, str]] = None,
    ) -> DrugMinerResponse:
        prompt = self._question_with_files(question, file_refs)
        function = (
            self._execute_api_sync
            if self.backend == "api"
            else self._execute_inprocess_sync
        )
        return await asyncio.to_thread(function, prompt)

    def extract_answer(self, response: DrugMinerResponse) -> str:
        return response.text

    async def download_outputs(self, dest_dir: Path) -> Optional[Path]:
        del dest_dir
        return None

    async def cleanup(self) -> None:
        self._uploaded.clear()
