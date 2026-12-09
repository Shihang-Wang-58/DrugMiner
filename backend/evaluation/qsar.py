"""Frozen-split M1c, ECFP4-RF, and ECFP4-XGBoost QSAR benchmarks."""

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from evaluation import SCHEMA_VERSION
from evaluation.contracts import make_manifest, sha256_file, utc_now


def _columns(frame: pd.DataFrame) -> Tuple[str, str]:
    lowered = {str(column).lower(): column for column in frame.columns}
    smiles = lowered.get("smiles") or lowered.get("drug")
    label = lowered.get("label") or lowered.get("y")
    if not smiles or not label:
        raise ValueError("Expected SMILES/Label or Drug/Y columns")
    return str(smiles), str(label)


def _load_splits(dataset_dir: Path, prefix: str) -> Dict[str, pd.DataFrame]:
    paths = {name: dataset_dir / (prefix + "_skeleton_scaffold_" + name + ".csv") for name in ("train", "valid", "test")}
    if not all(path.exists() for path in paths.values()):
        paths = {name: dataset_dir / (name + ".csv") for name in ("train", "valid", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen split(s): %s" % ", ".join(missing))
    return {name: pd.read_csv(path) for name, path in paths.items()}


def _fingerprints(smiles_values: List[str]) -> Tuple[np.ndarray, List[int]]:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    valid_indices = []
    for index, smiles in enumerate(smiles_values):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            continue
        vector = np.zeros((2048,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), vector)
        rows.append(vector)
        valid_indices.append(index)
    return np.asarray(rows), valid_indices


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, task_type: str) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

    if task_type == "classification":
        return {
            "auroc": float(roc_auc_score(y_true, y_pred)),
            "accuracy": float(accuracy_score(y_true, y_pred >= 0.5)),
        }
    from scipy.stats import spearmanr

    return {
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearmanr": float(spearmanr(y_true, y_pred).statistic),
    }


def _xy(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    smiles_column, label_column = _columns(frame)
    smiles = frame[smiles_column].astype(str).tolist()
    features, valid = _fingerprints(smiles)
    labels = frame.iloc[valid][label_column].astype(float).to_numpy()
    return features, labels, [smiles[index] for index in valid]


def run_fingerprint_baseline(splits: Dict[str, pd.DataFrame], baseline: str, task_type: str, seed: int) -> Dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    train_x, train_y, _ = _xy(splits["train"])
    valid_x, valid_y, _ = _xy(splits["valid"])
    test_x, test_y, test_smiles = _xy(splits["test"])
    candidates = []
    for min_leaf in (1, 2, 4):
        if baseline == "ECFP4_RF":
            cls = RandomForestClassifier if task_type == "classification" else RandomForestRegressor
            model = cls(n_estimators=500, min_samples_leaf=min_leaf, max_features="sqrt", random_state=seed, n_jobs=-1)
        elif baseline == "ECFP4_XGBoost":
            try:
                from xgboost import XGBClassifier, XGBRegressor
            except ImportError as exc:
                raise RuntimeError("XGBoost baseline requires requirements/evaluation.txt") from exc
            cls = XGBClassifier if task_type == "classification" else XGBRegressor
            objective = "binary:logistic" if task_type == "classification" else "reg:squarederror"
            model = cls(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=min_leaf, objective=objective, random_state=seed, n_jobs=-1)
        else:
            raise ValueError("Unknown fingerprint baseline: %s" % baseline)
        model.fit(train_x, train_y)
        valid_pred = model.predict_proba(valid_x)[:, 1] if task_type == "classification" else model.predict(valid_x)
        metric = _metrics(valid_y, valid_pred, task_type)
        score = metric["auroc"] if task_type == "classification" else -metric["rmse"]
        candidates.append((score, model, metric))
    _, best_model, validation_metrics = max(candidates, key=lambda item: item[0])
    combined_x = np.concatenate([train_x, valid_x], axis=0)
    combined_y = np.concatenate([train_y, valid_y], axis=0)
    best_model.fit(combined_x, combined_y)
    predictions = best_model.predict_proba(test_x)[:, 1] if task_type == "classification" else best_model.predict(test_x)
    return {
        "validation_metrics": validation_metrics,
        "test_metrics": _metrics(test_y, predictions, task_type),
        "predictions": [
            {"smiles": smiles, "label": float(label), "prediction": float(prediction)}
            for smiles, label, prediction in zip(test_smiles, test_y, predictions)
        ],
    }


def run_m1c(splits: Dict[str, pd.DataFrame], output_dir: Path, task_type: str, seed: int, epochs: int) -> Dict[str, Any]:
    from ouroboros_agent.config import get_config
    from ouroboros_agent.core.modeling import train_property_model
    from ouroboros_agent.core.qsar_tasks import _flatten_metrics, _link_model_files

    config = get_config()
    if str(config.ouroboros_app) not in sys.path:
        sys.path.insert(0, str(config.ouroboros_app))
    from model.QSAR import QSAR

    model_dir = output_dir / "Ouroboros_M1c"
    _link_model_files(config.get_model_path("Ouroboros_M1c"), model_dir)
    prefix = output_dir / "benchmark"
    for split_name, frame in splits.items():
        smiles_column, label_column = _columns(frame)
        frame[[smiles_column, label_column]].rename(columns={smiles_column: "SMILES", label_column: "Label"}).to_csv(str(prefix) + "_" + split_name + ".csv", index=False)
    metric = "AUROC" if task_type == "classification" else "SPEARMANR"
    predictor_name = "benchmark_m1c_seed_%d" % seed
    training = train_property_model(dataset_prefix=str(prefix), model_path=str(model_dir), predictor_name=predictor_name, smiles_column="SMILES", label_column="Label", metric=metric, random_seed=seed, epochs=epochs, patience=max(10, min(60, epochs // 3)))
    loaded = QSAR(model_name=str(model_dir), predictor_name=predictor_name, batch_size=48)
    test = pd.read_csv(str(prefix) + "_test.csv")
    predicted = loaded.predict_score(test, as_pandas=True).iloc[:, 0].astype(float).to_numpy()
    labels = test["Label"].astype(float).to_numpy()
    normalization = training.get("normalization") or None
    if task_type == "regression" and normalization:
        minimum = float(normalization["min_value"])
        maximum = float(normalization["max_value"])
        predicted = predicted * (maximum - minimum) + minimum
    return {
        "training_metrics": _flatten_metrics(training.get("metrics")),
        "normalization": normalization,
        "test_metrics": _metrics(labels, predicted, task_type),
        "predictions": [
            {"smiles": smiles, "label": float(label), "prediction": float(prediction)}
            for smiles, label, prediction in zip(test["SMILES"].astype(str), labels, predicted)
        ],
    }


def run_qsar(dataset_dir: Path, prefix: str, baseline: str, task_type: str, seed: int, output_dir: Path, epochs: int = 120, dry_run: bool = False) -> Dict[str, Any]:
    splits = _load_splits(dataset_dir, prefix)
    split_paths = []
    for split_name in ("train", "valid", "test"):
        preferred = dataset_dir / (prefix + "_skeleton_scaffold_" + split_name + ".csv")
        split_paths.append(preferred if preferred.exists() else dataset_dir / (split_name + ".csv"))
    plan = {"dataset": prefix, "baseline": baseline, "task_type": task_type, "seed": seed, "split_sizes": {key: len(value) for key, value in splits.items()}, "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in split_paths]}
    if dry_run:
        return {**plan, "dry_run": True}
    run_dir = output_dir / prefix / baseline / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if baseline == "Ouroboros_M1c":
        result = run_m1c(splits, run_dir, task_type, seed, epochs)
    else:
        result = run_fingerprint_baseline(splits, baseline, task_type, seed)
    payload = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), **plan, "wall_seconds": round(time.monotonic() - started, 6), **result}
    result_path = run_dir / "result.json"
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    predictions_path = run_dir / "predictions.csv"
    pd.DataFrame(payload["predictions"]).to_csv(predictions_path, index=False)
    manifest = make_manifest("qsar-%s-%s-%d" % (prefix, baseline, seed), "qsar", split_paths, seed=seed, models={"baseline": baseline})
    manifest["outputs"] = [
        {"path": str(result_path), "sha256": sha256_file(result_path)},
        {"path": str(predictions_path), "sha256": sha256_file(predictions_path), "rows": len(payload["predictions"])},
    ]
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**payload, "result_path": str(result_path), "predictions_path": str(predictions_path)}
