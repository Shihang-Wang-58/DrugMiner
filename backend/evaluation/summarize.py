#!/usr/bin/env python3
"""Backward-compatible wrapper around the evaluation v3 reporter."""

import argparse
import json
from pathlib import Path

from evaluation.reporting import summarize_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    payload = summarize_results(
        args.results,
        args.output,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

