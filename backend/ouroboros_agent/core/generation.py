"""
Molecular generation functionality: exploration, migration, and fusion.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, List, Union
import torch

# Add ouroboros to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ouroboros"))

from ouroboros_agent.config import get_config


def _set_random_seed(seed: int = 1207):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def check_molecule_reconstruction(
    smiles: str,
    model_path: str,
    job_name: str = "check"
) -> Dict:
    """
    Check if Ouroboros can reconstruct a molecule from its encoding.
    
    This is useful to verify that the chemical space around a molecule
    is well modeled before using it for generation tasks.
    
    Args:
        smiles: SMILES string of the molecule to check.
        model_path: Path to Ouroboros model directory.
        job_name: Name for this job.
    
    Returns:
        Dict containing:
            - original_smiles: Input SMILES
            - reconstructed: List of reconstructed SMILES at different temperatures
            - similarities: Cosine similarities of reconstructions
            - best_similarity: Highest similarity achieved
            - recommendation: Whether to proceed with generation
    
    Example:
        >>> result = check_molecule_reconstruction(
        ...     smiles="COC(=O)CCC/N=C1\\SCCN1Cc1ccccc1",
        ...     model_path="models/Ouroboros_M1c"
        ... )
    """
    from model.Ouroboros import Ouroboros
    from utils.chem import cal_SAScore, check_smiles_validity
    
    _set_random_seed()
    
    # Validate SMILES
    if check_smiles_validity(smiles) == 'smiles_unvaild':
        raise ValueError(f"Invalid SMILES: {smiles}")
    
    # Validate model path
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    # Create model
    ouroboros_model = Ouroboros(
        model_name=str(model_path),
        batch_size=128,
        predictor_info={},
        driver=None,
        mol4seed=True,
        driver_params={}
    )
    
    # Run check
    results = ouroboros_model.ouroboros_check(smiles)
    results['SAScore'] = results['smiles'].apply(cal_SAScore)
    
    # Analyze results
    best_similarity = results['Cosine'].max()
    
    recommendation = "proceed"
    if best_similarity < 0.8:
        recommendation = "caution"
    elif best_similarity < 0.9:
        recommendation = "acceptable"
    else:
        recommendation = "excellent"
    
    # Save results
    output_path = f"{job_name}_{model_path.name}_check.csv"
    results.to_csv(output_path, index=False)
    
    return {
        "original_smiles": smiles,
        "results_path": output_path,
        "reconstructed": results['smiles'].tolist(),
        "similarities": results['Cosine'].tolist(),
        "best_similarity": float(best_similarity),
        "recommendation": recommendation,
        "status": "success"
    }


def chemical_exploration(
    start_smiles: str,
    model_path: str,
    job_name: str = "exploration",
    mode: str = "scaffold_hopping",
    navigator_properties: Optional[List[str]] = None,
    optimizer: str = "AdamW",
    replica_num: int = 10,
    steps: int = 600,
    step_interval: int = 10,
    loud: float = 0.4,
    temperature: float = 0.6,
    learning_rate: float = 3.0e-5,
    flooding: List[float] = None,
    random_seed: int = 1207
) -> Dict:
    """
    Explore chemical space from a starting molecule.
    
    This function performs directed chemical evolution by optimizing 
    the molecular encoding vector using gradient-based methods.
    
    Args:
        start_smiles: SMILES of starting molecule.
        model_path: Path to Ouroboros model directory.
        job_name: Name for this exploration job.
        mode: Exploration mode:
            - "scaffold_hopping": Generate molecules with similar pharmacophore 
              profiles but diverse 2D structures.
            - "directional_optimization": Optimize molecular properties using
              trained predictors as navigators.
            - "directional_scaffold_hopping": Combine both strategies.
            - "harmonic_scaffold_hopping": Scaffold hopping with harmonic constraints.
            - "stochastic_propagation": Random walk in encoding space.
        navigator_properties: List of property predictor names to use as navigators
            for directional modes. Properties will be optimized towards 1.0.
        optimizer: Optimizer type (AdamW, MCMC).
        replica_num: Number of parallel replicas (1-600).
        steps: Number of optimization steps per replica (400-1200).
        step_interval: Interval for saving intermediate results.
        loud: Noise level for replica diversity (0.1-0.5).
        temperature: Sampling temperature (0.2-0.8).
        learning_rate: Learning rate (1.0e-5 to 1.0e-4).
        flooding: Flooding thresholds [low, high].
        random_seed: Random seed for reproducibility.
    
    Returns:
        Dict containing:
            - results_path: Path to generated molecules CSV
            - num_generated: Number of molecules generated
            - unique_molecules: Number of unique molecules
            - top_similarities: Top cosine similarities to start molecule
            - properties_optimized: Properties used for optimization
    
    Example:
        >>> result = chemical_exploration(
        ...     start_smiles="COC(=O)CCC/N=C1\\SCCN1Cc1ccccc1",
        ...     model_path="models/Ouroboros_M1c",
        ...     mode="directional_scaffold_hopping",
        ...     navigator_properties=["Solubility", "Lipophilicity"]
        ... )
    """
    from model.Ouroboros import Ouroboros
    from utils.chem import cal_SAScore, check_smiles_validity
    
    _set_random_seed(random_seed)
    
    # Validate SMILES
    mol4seed = True
    if check_smiles_validity(start_smiles) == 'smiles_unvaild':
        if mode != "stochastic_propagation":
            raise ValueError(f"Invalid SMILES: {start_smiles}")
        mol4seed = False
        start_smiles = None
    
    # Validate model path
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    # Build predictor info
    predictor_info = {}
    if navigator_properties:
        for prop in navigator_properties:
            predictor_info[prop] = 1.2  # Target value
    
    if flooding is None:
        flooding = [0.5, 0.7]
    
    # Handle different modes
    if mode in ['scaffold_hopping', 'directional_optimization', 
                'harmonic_scaffold_hopping', 'directional_scaffold_hopping']:
        
        ouroboros_model = Ouroboros(
            model_name=str(model_path),
            batch_size=128,
            predictor_info=predictor_info,
            driver=optimizer,
            mol4seed=mol4seed,
            driver_params={
                'replica_num': replica_num,
                'num_steps_per_replica': steps,
                'step_interval': step_interval,
                'loud': loud,
                'temperature': temperature,
                'learning_rate': learning_rate,
            },
            flooding=flooding,
        )
        
        results = ouroboros_model.directed_exploration(
            start_smiles=start_smiles,
            exploration_obj=mode
        )
        
    elif mode == 'stochastic_propagation':
        if start_smiles is None:
            raise ValueError("stochastic_propagation requires a valid SMILES")
            
        ouroboros_model = Ouroboros(
            model_name=str(model_path),
            batch_size=128,
            predictor_info={},
            driver=None,
            mol4seed=mol4seed,
            driver_params={}
        )
        
        results = ouroboros_model.stochastic_propagation(
            start_smiles,
            temperature=temperature,
            replica_num=replica_num,
            num_steps_per_replica=steps,
            loud=loud
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    # Post-process results
    results['SAScore'] = results['smiles'].apply(cal_SAScore)
    
    # Check for similarity column (may have different names or be missing)
    similarity_col = None
    for col in ['Cosine', 'cosine', 'similarity', 'Similarity']:
        if col in results.columns:
            similarity_col = col
            break
    
    if similarity_col:
        results.sort_values(similarity_col, ascending=False, inplace=True)
        top_similarities = results[similarity_col].head(10).tolist()
    else:
        # No similarity column - sort by SAScore (lower is better)
        results.sort_values('SAScore', ascending=True, inplace=True)
        top_similarities = []
    
    # Save results
    output_path = f"{job_name}_{model_path.name}_generation.csv"
    results.to_csv(output_path, index=False)
    
    # Compute statistics
    unique_smiles = results['smiles'].nunique()
    
    return {
        "results_path": output_path,
        "num_generated": len(results),
        "unique_molecules": unique_smiles,
        "top_similarities": top_similarities,
        "properties_optimized": list(predictor_info.keys()),
        "status": "success"
    }


def chemical_migration(
    ref_smiles: str,
    model_path: str,
    job_name: str = "migration",
    start_smiles: Optional[str] = None,
    mode: str = "migration",
    navigator_properties: Optional[List[str]] = None,
    mol4seed: bool = True,
    optimizer: str = "AdamW",
    replica_num: int = 10,
    steps: int = 600,
    step_interval: int = 10,
    loud: float = 0.4,
    temperature: float = 0.6,
    learning_rate: float = 1.0e-5,
    random_seed: int = 1207
) -> Dict:
    """
    Perform chemical migration from start molecule towards reference molecule.
    
    This function observes the transformation of chemical structures in the
    encoding space, optionally constrained by molecular properties.
    
    Args:
        ref_smiles: SMILES of reference/target molecule.
        model_path: Path to Ouroboros model directory.
        job_name: Name for this migration job.
        start_smiles: SMILES of starting molecule. If None, starts from the
            center of encoding space with added noise.
        mode: Migration mode:
            - "migration": Direct migration towards reference.
            - "restricted_migration": Migration with property constraints.
        navigator_properties: List of property names for restricted migration.
        mol4seed: Whether to use starting molecule as seed.
        optimizer: Optimizer type (AdamW, MCMC).
        replica_num: Number of parallel replicas.
        steps: Number of optimization steps.
        step_interval: Interval for saving results.
        loud: Noise level.
        temperature: Sampling temperature.
        learning_rate: Learning rate.
        random_seed: Random seed.
    
    Returns:
        Dict containing:
            - results_path: Path to generated molecules CSV
            - num_generated: Number of molecules in trajectory
            - trajectory_similarities: Similarities along migration path
            - final_similarity: Similarity of best molecule to reference
    
    Example:
        >>> result = chemical_migration(
        ...     ref_smiles="C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
        ...     start_smiles="COC(=O)CCC/N=C1\\SCCN1Cc1ccccc1",
        ...     model_path="models/Ouroboros_M1c"
        ... )
    """
    from model.Ouroboros import Ouroboros
    from utils.chem import cal_SAScore, check_smiles_validity
    
    _set_random_seed(random_seed)
    
    # Validate reference SMILES
    if check_smiles_validity(ref_smiles) == 'smiles_unvaild':
        raise ValueError(f"Invalid reference SMILES: {ref_smiles}")
    
    # Validate start SMILES if provided
    if start_smiles is not None:
        if check_smiles_validity(start_smiles) == 'smiles_unvaild':
            raise ValueError(f"Invalid start SMILES: {start_smiles}")
    
    # Validate model path
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    # Build predictor info
    predictor_info = {}
    if navigator_properties and mode == 'restricted_migration':
        for prop in navigator_properties:
            predictor_info[prop] = 1.2
    
    # Create model
    ouroboros_model = Ouroboros(
        model_name=str(model_path),
        batch_size=128,
        predictor_info=predictor_info,
        driver=optimizer,
        mol4seed=mol4seed,
        driver_params={
            'replica_num': replica_num,
            'num_steps_per_replica': steps,
            'step_interval': step_interval,
            'loud': loud,
            'temperature': temperature,
            'learning_rate': learning_rate,
        }
    )
    
    # Run migration
    results = ouroboros_model.directed_migration(
        ref_smiles=ref_smiles,
        start_smiles=start_smiles,
        migration_obj=mode
    )
    
    # Post-process
    results.sort_values('Cosine', ascending=False, inplace=True)
    results['SAScore'] = results['smiles'].apply(cal_SAScore)
    
    # Save results
    output_path = f"{job_name}_{model_path.name}_generation.csv"
    results.to_csv(output_path, index=False)
    
    return {
        "results_path": output_path,
        "num_generated": len(results),
        "trajectory_similarities": results['Cosine'].tolist(),
        "final_similarity": float(results['Cosine'].max()),
        "status": "success"
    }


def chemical_fusion(
    probe_dataset_path: str,
    fusion_targets: List[str],
    model_path: str,
    job_name: str = "fusion",
    smiles_column: str = "SMILES",
    target_column: str = "Target",
    id_column: str = "ID",
    predictor_constraints: Optional[Dict[str, float]] = None,
    fusion_temperature: float = 0.6,
    optimizer: str = "AdamW",
    replica_num: int = 10,
    steps: int = 600,
    step_interval: int = 10,
    loud: float = 0.4,
    temperature: float = 0.6,
    learning_rate: float = 1.0e-5,
    random_seed: int = 1207
) -> Dict:
    """
    Fuse molecules from multiple target groups to create chimeras.
    
    This function integrates molecules with multiple phenotypes or targets,
    producing chimeric molecules in the encoding space.
    
    Args:
        probe_dataset_path: Path to CSV file with probe molecules.
            Should contain SMILES, Target, and ID columns.
        fusion_targets: List of two target names to fuse (e.g., ["AURKA", "PI3Kg"]).
        model_path: Path to Ouroboros model directory.
        job_name: Name for this fusion job.
        smiles_column: Name of SMILES column.
        target_column: Name of target column.
        id_column: Name of ID column.
        predictor_constraints: Dict mapping property names to target values.
        fusion_temperature: Temperature for fusion sampling.
        optimizer: Optimizer type.
        replica_num: Number of replicas.
        steps: Optimization steps.
        step_interval: Save interval.
        loud: Noise level.
        temperature: Sampling temperature.
        learning_rate: Learning rate.
        random_seed: Random seed.
    
    Returns:
        Dict containing:
            - results_path: Path to generated molecules CSV
            - matrix_path: Path to similarity matrix CSV
            - num_generated: Number of fused molecules
            - target_1_molecules: Number of molecules from target 1
            - target_2_molecules: Number of molecules from target 2
            - top_scores: Top fusion scores
    
    Example:
        >>> result = chemical_fusion(
        ...     probe_dataset_path="probes.csv",
        ...     fusion_targets=["AURKA", "PI3Kg"],
        ...     model_path="models/Ouroboros_M1c"
        ... )
    """
    import pandas as pd
    from model.Ouroboros import Ouroboros
    from utils.chem import cal_SAScore
    
    _set_random_seed(random_seed)
    
    # Validate inputs
    if len(fusion_targets) != 2:
        raise ValueError("fusion_targets must contain exactly 2 targets")
    
    model_path = Path(model_path)
    probe_dataset_path = Path(probe_dataset_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if not probe_dataset_path.exists():
        raise FileNotFoundError(f"Probe dataset not found: {probe_dataset_path}")
    
    # Load probe dataset
    probe_datasets = pd.read_csv(probe_dataset_path)
    
    # Build predictor info
    predictor_info = {}
    if predictor_constraints:
        for prop, value in predictor_constraints.items():
            predictor_info[prop] = value
    
    # Determine mol4seed from learning_rate parameter
    mol4seed = True
    
    # Create model
    ouroboros_model = Ouroboros(
        model_name=str(model_path),
        batch_size=128,
        predictor_info=predictor_info,
        driver=optimizer,
        mol4seed=mol4seed,
        driver_params={
            'replica_num': replica_num,
            'num_steps_per_replica': steps,
            'step_interval': step_interval,
            'loud': loud,
            'temperature': temperature,
            'learning_rate': learning_rate,
        }
    )
    
    # Compute similarity matrix
    similarity_matrix = ouroboros_model.similarity_matrix(
        probe_datasets,
        smiles_column=smiles_column,
        label_column=target_column,
        id_column=id_column,
        reference_label=fusion_targets[0],
        query_label=fusion_targets[1],
        output_fn=job_name
    )
    
    matrix_path = f'{job_name}_matrix.csv'
    similarity_matrix.to_csv(matrix_path)
    
    # Get molecule lists for each target
    smiles_list_1 = probe_datasets[
        probe_datasets[target_column] == fusion_targets[0]
    ][smiles_column].tolist()
    
    smiles_list_2 = probe_datasets[
        probe_datasets[target_column] == fusion_targets[1]
    ][smiles_column].tolist()
    
    # Perform fusion
    results = ouroboros_model.chemical_fusion(
        ref_smiles={
            fusion_targets[0]: smiles_list_1,
            fusion_targets[1]: smiles_list_2
        },
        temperature=fusion_temperature
    )
    
    # Post-process
    results.sort_values('Score', ascending=False, inplace=True)
    results['SAScore'] = results['smiles'].apply(cal_SAScore)
    
    # Save results
    output_path = f"{job_name}_{model_path.name}_generation.csv"
    results.to_csv(output_path, index=False)
    
    return {
        "results_path": output_path,
        "matrix_path": matrix_path,
        "num_generated": len(results),
        "target_1": fusion_targets[0],
        "target_2": fusion_targets[1],
        "target_1_molecules": len(smiles_list_1),
        "target_2_molecules": len(smiles_list_2),
        "top_scores": results['Score'].head(10).tolist(),
        "status": "success"
    }
