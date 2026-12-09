#!/usr/bin/env python3
"""Resolve portable resource configuration before importing application code."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS = {
    "DRUGMINER_DATA_DIR": "data",
    "DRUGMINER_DB_PATH": "data/database/drugminer.sqlite3",
    "DRUGMINER_JOB_STORAGE_DIR": "runtime/jobs",
    "DRUGMINER_RESULT_STORAGE_DIR": "runtime/results",
    "DRUGMINER_USER_MODEL_DIR": "data/user_models",
    "OUROBOROS_MODELS_DIR": "weights/ouroboros",
    "OUROBOROS_DATASETS_DIR": "data/datasets",
    "XDOCK_HOME": "external/xdock",
    "BOLTZ_PATH": "external/boltz",
    "BOLTZ_CACHE": "cache/boltz",
    "VINA_PATH": "external/vina/vina",
}


def configure():
    from dotenv import load_dotenv

    os.environ["DRUGMINER_ROOT"] = str(ROOT)
    os.environ.setdefault("DRUGMINER_ENV_FILE", str(ROOT / "config/.env"))
    load_dotenv(os.environ["DRUGMINER_ENV_FILE"], override=False)
    for key, default in DEFAULT_PATHS.items():
        path = Path(os.path.expandvars(os.environ.get(key, default))).expanduser()
        os.environ[key] = str((ROOT / path).resolve() if not path.is_absolute() else path.resolve())
    boltz_python = os.environ.get("BOLTZ2_PYTHON") or os.environ.get("BOLTZ_PYTHON")
    if boltz_python:
        os.environ["BOLTZ2_PYTHON"] = boltz_python
        os.environ["BOLTZ_PYTHON"] = boltz_python
    # The legacy server used its API interpreter for XDock; preserve that fallback.
    # The independent Python >=3.10 environment is preferred and checked by doctor.
    if not os.environ.get("XDOCK_PYTHON"):
        os.environ["XDOCK_PYTHON"] = sys.executable
    executable_paths = [str(Path(os.environ["XDOCK_PYTHON"]).parent), str(ROOT / "external/vina")]
    if os.getenv("DRUGMINER_NODE"):
        executable_paths.insert(0, str(Path(os.environ["DRUGMINER_NODE"]).parent))
    os.environ["PATH"] = os.pathsep.join(executable_paths + [os.environ.get("PATH", "")])
    imports = [str(ROOT / "backend"), str(ROOT / "external/boltz/src"), str(ROOT / "external/xdock")]
    # Subprocesses must import the bundled Boltz/XDock source, including on this
    # host where the existing environment was installed editable elsewhere.
    os.environ["PYTHONPATH"] = os.pathsep.join(imports)
    sys.path[:0] = imports
    os.chdir(ROOT / "runtime")
    return ROOT


def main():
    configure()
    command = sys.argv[1]
    arguments = sys.argv[2:]
    file_entries = {
        "api": ROOT / "backend/run_api.py",
        "agent": ROOT / "backend/run_agent.py",
        "doctor": ROOT / "scripts/doctor.py",
    }
    if command in file_entries:
        path = file_entries[command]
        sys.argv = [str(path)] + arguments
        runpy.run_path(str(path), run_name="__main__")
    else:
        module = {"worker": "ouroboros_agent.worker", "mcp": "ouroboros_agent.mcp.server"}[command]
        sys.argv = [module] + arguments
        runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
