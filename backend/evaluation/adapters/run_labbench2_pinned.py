"""Launch the official LABBench2 CLI with a frozen dataset revision."""

import os
import sys
from pathlib import Path


def main() -> None:
    source_root_value = os.environ.get("DRUGMINER_LABBENCH_SOURCE_ROOT")
    revision = os.environ.get("DRUGMINER_LABBENCH_DATASET_REVISION")
    if not source_root_value or not revision:
        raise RuntimeError(
            "DRUGMINER_LABBENCH_SOURCE_ROOT and "
            "DRUGMINER_LABBENCH_DATASET_REVISION are required"
        )

    project_root = Path(__file__).resolve().parents[2]
    source_root = Path(source_root_value).resolve()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(source_root))

    from evals import loader

    original_load_dataset = loader.load_dataset

    def pinned_load_dataset(path, *args, **kwargs):
        if path == loader.LABBENCH2_HF_DATASET:
            requested = kwargs.get("revision")
            if requested and requested != revision:
                raise RuntimeError("Conflicting LABBench2 dataset revision")
            kwargs["revision"] = revision
        return original_load_dataset(path, *args, **kwargs)

    loader.load_dataset = pinned_load_dataset

    from evals.run_evals import main as official_main

    official_main()


if __name__ == "__main__":
    main()
