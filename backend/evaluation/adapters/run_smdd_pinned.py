"""Launch the official SMDD agent harness with frozen sampling controls."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def main() -> None:
    source_value = os.environ.get("DRUGMINER_SMDD_SOURCE_ROOT")
    if not source_value:
        raise RuntimeError("DRUGMINER_SMDD_SOURCE_ROOT is required")
    source_root = Path(source_value).resolve()
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(source_root))

    from agent_harness import config as config_module
    from agent_harness import run as official_run

    base_config = config_module.AgentConfig

    @dataclass
    class PinnedAgentConfig(base_config):
        temperature: float = float(
            os.environ.get("DRUGMINER_SMDD_TEMPERATURE", "0")
        )
        seed: int = int(os.environ.get("DRUGMINER_SMDD_SEED", "2026"))

    config_module.AgentConfig = PinnedAgentConfig
    official_run.AgentConfig = PinnedAgentConfig
    official_run.main()


if __name__ == "__main__":
    main()
