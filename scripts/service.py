#!/usr/bin/env python3
"""Manage this DrugMiner instance in tmux; never stop a different project."""
import argparse
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SERVICES = {
    "api": ("drugminer_api", int(os.getenv("DRUGMINER_API_PORT", "8001"))),
    "frontend": ("drugminer_frontend", int(os.getenv("DRUGMINER_FRONTEND_PORT", "3000"))),
}


def tmux(*args):
    return subprocess.run(["tmux"] + list(args), capture_output=True, text=True)


def exists(session):
    return tmux("has-session", "-t", session).returncode == 0


def owns(session):
    result = tmux("list-panes", "-t", session, "-F", "#{pane_current_path}")
    paths = [Path(line).resolve() for line in result.stdout.splitlines()]
    return result.returncode == 0 and bool(paths) and all(p == ROOT or ROOT in p.parents for p in paths)


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start(name):
    session, port = SERVICES[name]
    if exists(session):
        if not owns(session):
            raise RuntimeError("Session belongs to another project: " + session)
        print(name + " already running", flush=True)
        return
    if listening(port):
        raise RuntimeError("Port already in use: " + str(port))
    logs = ROOT / "runtime/logs"
    logs.mkdir(parents=True, exist_ok=True, mode=0o700)
    log = logs / (name + "_tmux.log")
    log.touch(mode=0o600, exist_ok=True)
    command = shlex.join([str(ROOT / "drugminer"), name, "--host", "0.0.0.0", "--port", str(port)])
    command = "exec " + command + " >> " + shlex.quote(str(log)) + " 2>&1"
    result = tmux("new-session", "-d", "-s", session, "-c", str(ROOT), command)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    for _ in range(50):
        if not exists(session):
            raise RuntimeError(name + " exited; inspect " + str(log))
        if listening(port):
            print(name + " started on port " + str(port), flush=True)
            return
        time.sleep(1)
    raise RuntimeError(name + " did not bind; inspect " + str(log))


def stop(name):
    session, port = SERVICES[name]
    if not exists(session):
        print(name + " is not running", flush=True)
        return
    if not owns(session):
        raise RuntimeError("Refusing to stop another project: " + session)
    tmux("send-keys", "-t", session, "C-c")
    for _ in range(10):
        if not exists(session):
            break
        time.sleep(1)
    if exists(session):
        result = tmux("kill-session", "-t", session)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
    print(name + " stopped", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "restart", "status"])
    parser.add_argument("target", nargs="?", choices=["api", "frontend", "all"], default="all")
    args = parser.parse_args()
    selected = list(SERVICES) if args.target == "all" else [args.target]
    if args.action in {"stop", "restart"}:
        for name in reversed(selected):
            stop(name)
    if args.action in {"start", "restart"}:
        for name in selected:
            start(name)
    if args.action == "status":
        for name in selected:
            session, port = SERVICES[name]
            print(name + ": " + ("running here" if owns(session) else "other project" if exists(session) else "stopped") + ", port=" + str(port))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
