"""
Molecular property modeling and prediction functionality.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, List, Union
import numpy as np
import pandas as pd
import torch

# Add ouroboros to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ouroboros"))

from ouroboros_agent.config import get_config


def train_property_model(
    dataset_prefix: str,
    model_path: str,
    predictor_name: str,
    smiles_column: str = "SMILES",
    label_column: str = "Label",
    metric: str = "SPEARMANR",
    random_seed: int = 1207,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    epochs: Optional[int] = None,
    patience: int = 60,
    hidden_dim: int = 12288,
    dropout_rate: Optional[float] = None
) -> Dict:
    """
    Train a molecular property prediction model (QSAR/ADMET).
    
    This function trains a property predictor using the Ouroboros encoder
    as the molecular representation.
    
    Args:
        dataset_prefix: Path prefix for dataset files. The function expects:
            - {dataset_prefix}_scaffold_train.csv
            - {dataset_prefix}_scaffold_valid.csv  
            - {dataset_prefix}_scaffold_test.csv
        model_path: Path to Ouroboros model directory.
        predictor_name: Name for the trained predictor.
        smiles_column: Name of the SMILES column in datasets.
        label_column: Name of the label column in datasets.
        metric: Validation metric. Options:
            - "SPEARMANR": Spearman correlation (regression)
            - "RMSE": Root mean squared error (regression)
            - "AUC": Area under ROC curve (classification)
            - "ACC": Accuracy (classification)
        random_seed: Random seed for reproducibility.
        batch_size: Training batch size. If None, auto-determined by dataset size.
        learning_rate: Learning rate. If None, auto-determined by dataset size.
        epochs: Number of training epochs. If None, auto-determined.
        patience: Early stopping patience.
        hidden_dim: Hidden dimension of the predictor network (2048-12288).
        dropout_rate: Dropout rate. If None, auto-determined by task type.
    
    Returns:
        Dict containing:
            - model_path: Path to saved predictor
            - metrics: Dict of evaluation metrics on test set
            - training_info: Training configuration used
    
    Example:
        >>> result = train_property_model(
        ...     dataset_prefix="datasets/Solubility/Solubility_skeleton",
        ...     model_path="models/Ouroboros_M1c",
        ...     predictor_name="Solubility",
        ...     metric="SPEARMANR"
        ... )
    """
    from model.QSAR import QSAR
    
    # Set random seeds
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
    
    # Validate paths
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    # Load datasets
    train_path = f"{dataset_prefix}_train.csv"
    valid_path = f"{dataset_prefix}_valid.csv"
    test_path = f"{dataset_prefix}_test.csv"
    
    for path in [train_path, valid_path, test_path]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
    
    train_data = pd.read_csv(train_path)
    val_data = pd.read_csv(valid_path)
    test_data = pd.read_csv(test_path)
    
    print(f"{predictor_name} Training Set: {len(train_data)} samples")
    print(f"{predictor_name} Validation Set: {len(val_data)} samples")
    print(f"{predictor_name} Test Set: {len(test_data)} samples")
    
    # Determine task type and normalize
    label_dict = {label_column: metric}
    
    max_value = train_data[label_column].max()
    min_value = train_data[label_column].min()
    
    if min_value == 0.0 and max_value == 1.0:
        task_type = 'binary'
        print(f'NOTE: binary classification task detected.')
    else:
        task_type = 'regression'
        print(f'NOTE: regression task detected. Normalizing labels...')
        print(f'NOTE: max value: {max_value}, min value: {min_value}')
        
        # Normalize to [0, 1]
        for df in [train_data, val_data, test_data]:
            df[label_column] = df[label_column].apply(
                lambda x: (x - min_value) / (max_value - min_value)
            )
    
    # Auto-determine hyperparameters based on dataset size
    n_train = len(train_data)
    
    if batch_size is None:
        if n_train > 20000:
            batch_size = 128
        elif n_train > 5000:
            batch_size = 96
        elif n_train > 1000:
            batch_size = 64
        else:
            batch_size = 48
    
    if learning_rate is None:
        if n_train > 20000:
            learning_rate = 3.0e-5
        else:
            learning_rate = 1.0e-5
    
    batch_group = 10 if n_train > 1000 else 5
    
    if epochs is None:
        epochs = (batch_group * 2000 * batch_size // n_train) + 1
    
    if dropout_rate is None:
        dropout_rate = 0.3 if task_type == 'binary' else 0.1
    
    print(f"NOTE: Using batch_size={batch_size}, lr={learning_rate}, epochs={epochs}")
    
    # Create QSAR model
    qsar_model = QSAR(
        model_name=str(model_path),
        predictor_name=predictor_name,
        batch_size=batch_size,
        predictor_info={
            'smiles_name': smiles_column,
            'task_type': task_type,
            'label_dict': label_dict,
        },
        params={
            "hidden_dim": hidden_dim,
            "dropout_rate": dropout_rate,
            "activation": 'SiLU',
            "projection_transform": 'Sigmoid',
            "linear_projection": False
        }
    )
    
    # Train model
    qsar_model.fit(
        train_data.sample(frac=1.0, random_state=random_seed),
        val_data,
        epochs=epochs,
        learning_rate=learning_rate,
        optim_type='AdamW',
        weight_decay=0.01,
        patience=patience,
    )
    
    # Evaluate on test set
    test_metrics = qsar_model.evaluate(test_data)
    
    # Save model info
    saved_model_path = model_path / predictor_name
    
    return {
        "model_path": str(saved_model_path),
        "metrics": test_metrics,
        "training_info": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "task_type": task_type,
            "hidden_dim": hidden_dim,
            "dropout_rate": dropout_rate,
            "train_samples": n_train,
            "valid_samples": len(val_data),
            "test_samples": len(test_data)
        },
        "normalization": {
            "min_value": min_value,
            "max_value": max_value
        } if task_type == 'regression' else None,
        "status": "success"
    }


def predict_properties(
    model_path: str,
    dataset_path: str,
    smiles_column: str = "SMILES",
    properties: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    batch_size: int = 512
) -> Dict:
    """
    Predict molecular properties using trained predictors.
    
    This function applies all available (or specified) property predictors
    to molecules in the dataset.
    
    Args:
        model_path: Path to Ouroboros model directory containing predictors.
        dataset_path: Path to dataset CSV file with molecules.
        smiles_column: Name of the SMILES column.
        properties: List of property names to predict. If None, uses all
            available predictors in the model directory.
        output_path: Path to save prediction results. If None, auto-generated.
        batch_size: Batch size for prediction.
    
    Returns:
        Dict containing:
            - results_path: Path to predictions CSV
            - properties_predicted: List of predicted properties
            - num_molecules: Number of molecules processed
            - predictions_summary: Summary statistics for each property
    
    Example:
        >>> result = predict_properties(
        ...     model_path="models/Ouroboros_M1c",
        ...     dataset_path="molecules.csv",
        ...     properties=["Solubility", "Lipophilicity"]
        ... )
    """
    from model.Ouroboros import Ouroboros
    from utils.chem import prepare
    
    # Validate paths
    model_path = Path(model_path)
    dataset_path = Path(dataset_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    # Load dataset
    data = pd.read_csv(dataset_path)
    data = prepare(data, smiles_column=smiles_column, standardize=False)
    
    num_molecules = len(data)
    print(f"NOTE: Processing {num_molecules} molecules...")
    
    # Find available predictors
    available_predictors = []
    for item in model_path.iterdir():
        if item.is_dir() and (item / "Decoder.pt").exists():
            available_predictors.append(item.name)
    
    if properties is not None:
        # Filter to requested properties
        predictors_to_use = []
        for prop in properties:
            # Check for exact match or pattern match (e.g., Solubility_1, Solubility_2)
            matches = [p for p in available_predictors if p.startswith(prop)]
            predictors_to_use.extend(matches)
        predictors_to_use = list(set(predictors_to_use))
    else:
        predictors_to_use = available_predictors
    
    if not predictors_to_use:
        raise ValueError(f"No predictors found. Available: {available_predictors}")
    
    print(f"NOTE: Using predictors: {predictors_to_use}")
    
    # Predict with each predictor
    results = data.copy()
    predictions_summary = {}
    
    for predictor_name in predictors_to_use:
        print(f"NOTE: Running {predictor_name}...")
        
        predictor = Ouroboros(
            model_name=str(model_path),
            batch_size=batch_size,
            predictor_info={predictor_name: 1.0},
            generator=False
        )
        
        results = predictor.predict_scores(results, smiles_column=smiles_column)
        
        # Get the column name (may have dots replaced with underscores)
        col_name = predictor_name.replace('.', '_')
        if col_name in results.columns:
            predictions_summary[predictor_name] = {
                "mean": float(results[col_name].mean()),
                "std": float(results[col_name].std()),
                "min": float(results[col_name].min()),
                "max": float(results[col_name].max())
            }
    
    # Aggregate predictions by base property name
    base_properties = set()
    for pred_name in predictors_to_use:
        # Extract base name (e.g., "Solubility" from "Solubility_1")
        parts = pred_name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            base_properties.add(parts[0])
        else:
            base_properties.add(pred_name)
    
    for base_prop in base_properties:
        related_cols = [p.replace('.', '_') for p in predictors_to_use if p.startswith(base_prop)]
        related_cols = [c for c in related_cols if c in results.columns]
        
        if len(related_cols) > 1:
            results[f'{base_prop}_mean'] = results[related_cols].mean(axis=1)
            results[f'{base_prop}_std'] = results[related_cols].std(axis=1)
    
    # Save results
    if output_path is None:
        output_path = dataset_path.parent / f"{dataset_path.stem}_predictions.csv"
    else:
        output_path = Path(output_path)
    
    results.to_csv(output_path, index=False)
    
    return {
        "results_path": str(output_path),
        "properties_predicted": predictors_to_use,
        "num_molecules": num_molecules,
        "predictions_summary": predictions_summary,
        "status": "success"
    }
