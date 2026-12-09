"""Serializable Ouroboros M1c QSAR training task."""

import hashlib
import json
import os
import random
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ouroboros_agent.config import get_config
from ouroboros_agent.core.auth_storage import now_iso
from ouroboros_agent.core.job_manager import JobStatus, job_manager
from ouroboros_agent.core.result_storage import result_storage
from ouroboros_agent.core.task_queue import NonRetryableTaskError
from ouroboros_agent.core.user_models import (
    create_user_model,
    directory_size,
    ensure_model_quota,
    get_user_model,
)


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return safe[:60] or "UserQSAR"


def _link_model_files(base_model_path: Path, private_model_path: Path) -> None:
    private_model_path.mkdir(parents=True, exist_ok=True)
    for item in base_model_path.iterdir():
        if not item.is_file():
            continue
        target = private_model_path / item.name
        if target.exists():
            continue
        try:
            os.symlink(item, target)
        except OSError:
            shutil.copy2(item, target)


def _scaffold_key(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return smiles
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    scaffold_smiles = Chem.MolToSmiles(scaffold) if scaffold is not None else ""
    return scaffold_smiles or Chem.MolToSmiles(molecule)


def _split_by_scaffold(dataframe, seed: int) -> Tuple[Any, Any, Any]:
    rng = random.Random(seed)
    buckets = []
    for _, group in dataframe.groupby("Scaffold", sort=False):
        indices = list(group.index)
        rng.shuffle(indices)
        buckets.append(indices)
    buckets.sort(key=len, reverse=True)
    target_test = max(1, int(round(len(dataframe) * 0.30)))
    target_valid = max(1, int(round(len(dataframe) * 0.10)))
    test_indices, valid_indices, train_indices = [], [], []
    for bucket in buckets:
        if len(test_indices) + len(bucket) <= target_test or not test_indices:
            test_indices.extend(bucket)
        elif len(valid_indices) + len(bucket) <= target_valid or not valid_indices:
            valid_indices.extend(bucket)
        else:
            train_indices.extend(bucket)
    if not train_indices or not valid_indices:
        all_indices = list(dataframe.index)
        rng.shuffle(all_indices)
        test_cut = max(1, int(round(len(all_indices) * 0.30)))
        valid_cut = test_cut + max(1, int(round(len(all_indices) * 0.10)))
        test_indices = all_indices[:test_cut]
        valid_indices = all_indices[test_cut:valid_cut]
        train_indices = all_indices[valid_cut:]
    columns = ["SMILES", "Label"]
    return (
        dataframe.loc[train_indices, columns].reset_index(drop=True),
        dataframe.loc[valid_indices, columns].reset_index(drop=True),
        dataframe.loc[test_indices, columns].reset_index(drop=True),
    )


def _flatten_metrics(metrics_object: Any) -> Dict[str, float]:
    metrics = {}
    try:
        if isinstance(metrics_object, tuple):
            metric_table, test_score = metrics_object
            metrics["test_score"] = float(test_score)
        else:
            metric_table = metrics_object
        if hasattr(metric_table, "to_dict"):
            for metric_name, values in metric_table.to_dict().items():
                if isinstance(values, dict):
                    candidates = values.values()
                else:
                    candidates = [values]
                for value in candidates:
                    try:
                        metrics[str(metric_name).lower()] = float(value)
                        break
                    except (TypeError, ValueError):
                        continue
    except Exception:
        pass
    return metrics


def _versions() -> Dict[str, str]:
    versions = {}
    for package in ("numpy", "pandas", "rdkit", "torch", "dgl", "dgllife"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def _cancelled(job_id: str, base: Dict[str, Any]) -> Dict[str, Any]:
    job_manager.update_job(
        job_id,
        status=JobStatus.CANCELLED.value,
        progress=0.0,
        error="Job cancellation requested",
    )
    return {**base, "status": "cancelled", "error": "Job cancellation requested"}


def train_qsar_task(job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from ouroboros_agent.core.modeling import train_property_model

    config = get_config()
    if str(config.ouroboros_app) not in sys.path:
        sys.path.insert(0, str(config.ouroboros_app))
    from model.QSAR import QSAR

    user_id = str(payload["user_id"])
    clean_name = str(payload.get("model_name") or "UserQSAR")[:80]
    requested_task = str(payload.get("task_type") or "auto")
    metric = str(payload.get("metric") or "SPEARMANR").upper()
    epochs = int(payload.get("epochs") or 120)
    random_seed = int(payload.get("random_seed") or 1207)
    rows: List[Dict[str, Any]] = list(payload.get("rows") or [])
    user_model_id = str(payload["user_model_id"])
    base_response = {
        "job_id": job_id,
        "model_name": clean_name,
        "task_type": requested_task,
        "n_total": len(rows),
        "n_valid": 0,
        "n_invalid": 0,
        "train_size": 0,
        "test_size": 0,
        "metrics": {},
        "predictions": [],
        "invalid_rows": [],
        "download_url": None,
        "expires_at": None,
        "user_model_id": None,
    }

    base_model_path = config.get_model_path("Ouroboros_M1c")
    if not base_model_path.exists():
        raise NonRetryableTaskError("Ouroboros_M1c model path not found: %s" % base_model_path)

    valid_rows = []
    invalid_rows = []
    for index, row in enumerate(rows, start=1):
        smiles = str(row.get("smiles") or "").strip()
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None:
            invalid_rows.append({"row": index, "smiles": smiles, "reason": "Invalid SMILES"})
            continue
        try:
            label = float(row.get("label"))
        except (TypeError, ValueError):
            invalid_rows.append({"row": index, "smiles": smiles, "reason": "Invalid label"})
            continue
        valid_rows.append({"row": index, "SMILES": Chem.MolToSmiles(molecule), "Label": label})

    if len(valid_rows) < 30:
        raise NonRetryableTaskError("Only %d valid molecules found; at least 30 are required" % len(valid_rows))
    if job_manager.is_cancel_requested(job_id):
        return _cancelled(job_id, base_response)
    job_manager.update_job(job_id, progress=15.0)

    labels = np.array([row["Label"] for row in valid_rows], dtype=float)
    unique_labels = np.unique(labels)
    if requested_task == "auto":
        task_type = "classification" if len(unique_labels) == 2 and set(unique_labels).issubset({0.0, 1.0}) else "regression"
    else:
        task_type = requested_task
    if task_type == "classification" and not (len(unique_labels) == 2 and set(unique_labels).issubset({0.0, 1.0})):
        raise NonRetryableTaskError("Binary classification labels must be encoded as 0 and 1")
    if task_type == "regression" and float(np.std(labels)) == 0.0:
        raise NonRetryableTaskError("Regression labels must not all be identical")

    job_dir = config.datasets_dir / "user_qsar" / user_id / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    private_model_path = job_dir / "Ouroboros_M1c"
    _link_model_files(base_model_path, private_model_path)

    safe_run_name = _safe_name(clean_name)
    dataset_prefix = job_dir / (safe_run_name + "_skeleton")
    predictor_name = "%s_%s_M1c" % (safe_run_name, job_id)
    dataset = pd.DataFrame(valid_rows)
    dataset["Scaffold"] = dataset["SMILES"].apply(_scaffold_key)
    raw_path = job_dir / "data.csv"
    dataset[["SMILES", "Label"]].to_csv(raw_path, index=False)
    train_df, valid_df, test_df = _split_by_scaffold(dataset, random_seed)
    train_df.to_csv(str(dataset_prefix) + "_train.csv", index=False)
    valid_df.to_csv(str(dataset_prefix) + "_valid.csv", index=False)
    test_df.to_csv(str(dataset_prefix) + "_test.csv", index=False)
    if job_manager.is_cancel_requested(job_id):
        return _cancelled(job_id, base_response)
    job_manager.update_job(job_id, progress=30.0)

    effective_metric = "AUROC" if task_type == "classification" and metric in {"SPEARMANR", "RMSE", "MAE", "PEARSONR"} else metric
    training = train_property_model(
        dataset_prefix=str(dataset_prefix),
        model_path=str(private_model_path),
        predictor_name=predictor_name,
        smiles_column="SMILES",
        label_column="Label",
        metric=effective_metric,
        random_seed=random_seed,
        epochs=epochs,
        patience=min(60, max(10, epochs // 3)),
    )
    if job_manager.is_cancel_requested(job_id):
        return _cancelled(job_id, base_response)
    job_manager.update_job(job_id, progress=85.0)

    metrics = _flatten_metrics(training.get("metrics"))
    normalization = training.get("normalization") or None
    loaded_model = QSAR(
        model_name=str(private_model_path),
        predictor_name=predictor_name,
        batch_size=training.get("training_info", {}).get("batch_size", 48),
    )
    predictions = loaded_model.predict_score(test_df, as_pandas=True)
    prediction_column = predictions.columns[0]
    prediction_rows = []
    for index, row in test_df.reset_index(drop=True).iterrows():
        value = float(predictions.iloc[index][prediction_column])
        item = {"row": int(index + 1), "smiles": row["SMILES"], "label": float(row["Label"]), "prediction": value}
        if task_type == "classification":
            item["probability"] = value
            item["prediction"] = 1.0 if value >= 0.5 else 0.0
        elif normalization:
            minimum = float(normalization.get("min_value", 0.0))
            maximum = float(normalization.get("max_value", 1.0))
            item["prediction_normalized"] = value
            item["prediction"] = value * (maximum - minimum) + minimum
        prediction_rows.append(item)

    output_rows = []
    for item in prediction_rows:
        output_rows.append({
            "split": "test", "row": item["row"], "smiles": item["smiles"],
            "label": item["label"], "prediction": item["prediction"],
            "prediction_normalized": item.get("prediction_normalized", ""),
            "probability": item.get("probability", ""),
        })
    for item in invalid_rows:
        output_rows.append({
            "split": "invalid", "row": item["row"], "smiles": item["smiles"],
            "label": "", "prediction": "", "prediction_normalized": "",
            "probability": "", "reason": item["reason"],
        })
    stored = result_storage.store_result(
        job_id=job_id,
        content=pd.DataFrame(output_rows).to_csv(index=False),
        filename="ouroboros_qsar_%s.csv" % job_id,
        content_type="text/csv",
        user_id=user_id,
    )

    stable_model_path = config.datasets_dir / "user_models" / user_id / user_model_id / "Ouroboros_M1c"
    existing = get_user_model(user_model_id, include_deleted=True)
    if existing is None:
        estimated_size = directory_size(private_model_path)
        ensure_model_quota(user_id, estimated_size)
        stable_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(private_model_path, stable_model_path, symlinks=True, dirs_exist_ok=True)
        model_metrics = dict(metrics)
        if normalization:
            model_metrics["normalization"] = normalization
        manifest = {
            "schema_version": "1.0",
            "created_at": now_iso(),
            "job_id": job_id,
            "source_model": "Ouroboros_M1c",
            "task_type": task_type,
            "metric": effective_metric,
            "partition_method": "skeleton",
            "random_seed": random_seed,
            "epochs": epochs,
            "dataset_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "split_sizes": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
            "software": _versions(),
        }
        if payload.get("activity_dataset"):
            manifest["activity_dataset"] = payload["activity_dataset"]
        (stable_model_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        create_user_model(
            user_id=user_id,
            model_id=user_model_id,
            name=clean_name,
            description="Ouroboros M1c QSAR trained from a user dataset",
            job_id=job_id,
            model_type="qsar",
            task_type=task_type,
            ouroboros_model="Ouroboros_M1c",
            predictor_name=predictor_name,
            model_dir=str(stable_model_path),
            metric=effective_metric,
            metrics=model_metrics,
            manifest=manifest,
            size_bytes=directory_size(stable_model_path.parent),
            train_size=len(train_df),
            valid_size=len(valid_df),
            test_size=len(test_df),
            n_valid=len(valid_rows),
            n_invalid=len(invalid_rows),
        )

    return {
        **base_response,
        "status": "success",
        "task_type": task_type,
        "n_valid": len(valid_rows),
        "n_invalid": len(invalid_rows),
        "train_size": len(train_df),
        "test_size": len(test_df),
        "metrics": metrics,
        "predictions": prediction_rows[:500],
        "invalid_rows": invalid_rows[:50],
        "download_url": result_storage.get_download_url(stored.id),
        "expires_at": stored.expires_at,
        "user_model_id": user_model_id,
        "summary": "Trained custom %s QSAR model with Ouroboros_M1c on %d valid molecules" % (task_type, len(valid_rows)),
        "dataset_prefix": str(dataset_prefix),
        "model_path": str(stable_model_path / predictor_name),
        "partition_method": "skeleton",
        "metric": effective_metric,
        "epochs": epochs,
        "valid_size": len(valid_df),
    }
