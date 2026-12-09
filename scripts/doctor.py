#!/usr/bin/env python3
"""Validate a DrugMiner host without modifying it."""

import argparse
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def result(name, ok, required=True, detail=""):
    return {"name": name, "ok": bool(ok), "required": bool(required), "detail": str(detail)}


def package_check(distribution, module=None, required=True, expected=None):
    module = module or distribution.replace("-", "_")
    try:
        version = metadata.version(distribution)
        importlib.import_module(module)
        ok = expected is None or version == expected
        detail = version if ok or expected is None else "%s (expected %s)" % (version, expected)
        return result("package:%s" % distribution, ok, required, detail)
    except Exception as exc:
        return result("package:%s" % distribution, False, required, exc)


def command_version(command, args, minimum=None):
    path = shutil.which(command)
    if not path:
        return result("command:%s" % command, False, True, "not found")
    try:
        completed = subprocess.run([path] + args, text=True, capture_output=True, timeout=15)
        output = (completed.stdout or completed.stderr).strip().splitlines()
        detail = output[0] if output else path
        ok = completed.returncode == 0
        if ok and minimum:
            match = __import__("re").search(r"(\d+)\.(\d+)\.(\d+)", detail)
            version_tuple = tuple(int(part) for part in match.groups()) if match else (0, 0, 0)
            ok = version_tuple >= tuple(minimum)
            if not ok:
                detail += " (requires >=%s)" % ".".join(str(part) for part in minimum)
        return result("command:%s" % command, ok, True, detail)
    except Exception as exc:
        return result("command:%s" % command, False, True, exc)


def database_path():
    path = Path(os.getenv("DRUGMINER_DB_PATH", ROOT / "data" / "database" / "drugminer.sqlite3"))
    return path if path.is_absolute() else ROOT / path


def check_database():
    path = database_path()
    if not path.exists():
        return result("sqlite", False, True, "%s: not found" % path)
    try:
        conn = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
        value = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conn.close()
        return result("sqlite", value == "ok", True, "%s: %s" % (path, value))
    except Exception as exc:
        return result("sqlite", False, True, exc)


def check_private_path(name, path, kind, allow_missing=False):
    path = Path(path)
    if not path.exists():
        return result(name, bool(allow_missing), True, "%s: not found" % path)
    if path.is_symlink():
        return result(name, False, True, "%s: symbolic links are not allowed" % path)
    expected_type = path.is_dir() if kind == "directory" else path.is_file()
    mode = path.stat().st_mode & 0o777
    expected_mode = 0o700 if kind == "directory" else 0o600
    ok = expected_type and mode == expected_mode
    detail = "%s mode=%04o expected=%04o" % (path, mode, expected_mode)
    return result(name, ok, True, detail)


def check_models():
    model_dir = Path(os.getenv("OUROBOROS_MODELS_DIR", ROOT / "weights" / "ouroboros")) / "Ouroboros_M1c"
    required = ["MolEncoder.pt", "Pooling.pt", "encoder_config.json", "vocabularies.json"]
    missing = [name for name in required if not (model_dir / name).exists()]
    return result("model:Ouroboros_M1c", not missing, True, "missing: %s" % ", ".join(missing) if missing else model_dir)


def check_external(name, root_env, python_env, default_root, default_python):
    root = Path(os.getenv(root_env, default_root)).expanduser()
    python = Path(os.getenv(python_env, default_python)).expanduser()
    ok = root.exists() and python.exists()
    detail = "root=%s python=%s" % (root, python)
    if ok and name == "XDock":
        version = subprocess.run([str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True, text=True, timeout=15)
        parts = tuple(int(part) for part in version.stdout.strip().split(".")) if version.returncode == 0 else ()
        if parts < (3, 10):
            ok = False
            detail += " (XDock declares Python >=3.10; create the independent environment)"
    return result("external:%s" % name, ok, False, detail)


def check_redis():
    backend = os.getenv("DRUGMINER_QUEUE_BACKEND", "local").strip().lower()
    if backend != "rq":
        return result("queue", True, False, "local backend")
    try:
        import redis
        client = redis.Redis.from_url(os.getenv("DRUGMINER_REDIS_URL", "redis://127.0.0.1:6379/0"))
        client.ping()
        return result("queue", True, True, "Redis reachable")
    except Exception as exc:
        return result("queue", False, True, exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    parser.add_argument("--strict", action="store_true", help="exit non-zero for required failures")
    parser.add_argument("--profile", choices=["core", "ouroboros"], default="ouroboros",
                        help="core checks dependencies/local state; ouroboros also requires the base encoder")
    args = parser.parse_args()

    checks = []
    checks.append(result("python", sys.version_info[:2] == (3, 9), True, sys.version.split()[0]))
    checks.extend([
        package_check("fastapi", expected="0.124.0"),
        package_check("pydantic", expected="2.11.7"),
        package_check("numpy", expected="1.23.5"),
        package_check("pandas", expected="1.5.3"),
        package_check("torch", expected="2.2.1+cu121"),
        package_check("dgl", expected="2.4.0+cu121"),
        package_check("dgllife", expected="0.3.2"),
        package_check("rdkit"),
    ])
    try:
        duplicate = metadata.version("rdkit-pypi")
        checks.append(result("package:rdkit-duplicate", False, False, "rdkit-pypi %s is also installed; use one RDKit distribution in a clean environment" % duplicate))
    except metadata.PackageNotFoundError:
        checks.append(result("package:rdkit-duplicate", True, False, "single distribution"))

    checks.append(command_version("node", ["--version"], minimum=(24, 14, 1)))
    checks.append(check_database())
    db_path = database_path()
    checks.extend([
        check_private_path("permission:.env", ROOT / "config" / ".env", "file", allow_missing=True),
        check_private_path("permission:data", db_path.parent, "directory"),
        check_private_path("permission:sqlite", db_path, "file"),
        check_private_path("permission:attachments", ROOT / "data" / "attachments", "directory", allow_missing=True),
        check_private_path("permission:results", ROOT / "runtime" / "results", "directory", allow_missing=True),
        check_private_path("permission:jobs", ROOT / "runtime" / "jobs", "directory", allow_missing=True),
        check_private_path("permission:logs", ROOT / "runtime" / "logs", "directory", allow_missing=True),
        check_private_path("permission:backups", ROOT / "runtime" / "backups", "directory", allow_missing=True),
    ])
    models = check_models()
    models["required"] = args.profile == "ouroboros"
    checks.append(models)
    checks.append(check_redis())
    checks.append(check_external(
        "XDock", "XDOCK_HOME", "XDOCK_PYTHON",
        str(ROOT / "external" / "xdock"),
        sys.executable,
    ))
    checks.append(check_external(
        "Boltz2", "BOLTZ_PATH", "BOLTZ2_PYTHON",
        str(ROOT / "external" / "boltz"),
        sys.executable,
    ))
    checks.append(result("frontend:lockfile", (ROOT / "frontend" / "package-lock.json").exists(), True, ROOT / "frontend" / "package-lock.json"))

    required_failures = [item for item in checks if item["required"] and not item["ok"]]
    payload = {
        "status": "ok" if not required_failures else "error",
        "root": str(ROOT),
        "checks": checks,
        "required_failures": len(required_failures),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        for item in checks:
            label = "OK" if item["ok"] else ("FAIL" if item["required"] else "WARN")
            print("%-4s %-28s %s" % (label, item["name"], item["detail"]))
        print("\nRequired failures: %d" % len(required_failures))
    if args.strict and required_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
