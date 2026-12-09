"""
Virtual screening functionality using PharmProfiler.
"""

import os
import sys
import gc
from pathlib import Path
from typing import Optional, Dict, List, Union, Tuple
import pandas as pd

# Add ouroboros to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ouroboros"))

from ouroboros_agent.config import get_config


def calculate_similarity(
    smiles1: str,
    smiles2: str,
    fingerprint: str = "morgan",
    radius: int = 2,
    n_bits: int = 2048
) -> Dict:
    """
    Calculate Tanimoto similarity between two molecules using RDKit fingerprints.
    
    This is a lightweight function that doesn't require loading Ouroboros models.
    
    Args:
        smiles1: First SMILES string.
        smiles2: Second SMILES string.
        fingerprint: Fingerprint type - "morgan", "rdkit", "maccs", "topological".
        radius: Radius for Morgan fingerprints (default: 2).
        n_bits: Number of bits for fingerprints (default: 2048).
    
    Returns:
        Dict with similarity score and molecule info.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, MACCSkeys, RDKFingerprint
    from rdkit import DataStructs
    
    # Parse molecules
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    
    if mol1 is None:
        return {
            "error": f"Invalid SMILES: {smiles1}",
            "smiles1": smiles1,
            "smiles2": smiles2,
            "similarity": None
        }
    if mol2 is None:
        return {
            "error": f"Invalid SMILES: {smiles2}",
            "smiles1": smiles1,
            "smiles2": smiles2,
            "similarity": None
        }
    
    # Canonicalize
    can_smiles1 = Chem.MolToSmiles(mol1)
    can_smiles2 = Chem.MolToSmiles(mol2)
    
    # Generate fingerprints
    if fingerprint == "morgan":
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius, nBits=n_bits)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius, nBits=n_bits)
    elif fingerprint == "rdkit":
        fp1 = RDKFingerprint(mol1, fpSize=n_bits)
        fp2 = RDKFingerprint(mol2, fpSize=n_bits)
    elif fingerprint == "maccs":
        fp1 = MACCSkeys.GenMACCSKeys(mol1)
        fp2 = MACCSkeys.GenMACCSKeys(mol2)
    elif fingerprint == "topological":
        fp1 = AllChem.GetTopologicalTorsionFingerprint(mol1)
        fp2 = AllChem.GetTopologicalTorsionFingerprint(mol2)
    else:
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius, nBits=n_bits)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius, nBits=n_bits)
    
    # Calculate Tanimoto similarity
    similarity = DataStructs.TanimotoSimilarity(fp1, fp2)
    
    return {
        "smiles1": can_smiles1,
        "smiles2": can_smiles2,
        "similarity": float(similarity),
        "fingerprint": fingerprint,
        "metric": "tanimoto"
    }


def calculate_similarity_ouroboros(
    smiles1: str,
    smiles2: str,
    model_path: str,
    metric: str = "Cosine"
) -> Dict:
    """
    Calculate molecular similarity using Ouroboros embeddings.
    
    This provides deep learning-based similarity that captures
    pharmacological and structural features.
    
    Args:
        smiles1: First SMILES string.
        smiles2: Second SMILES string.
        model_path: Path to Ouroboros model.
        metric: Similarity metric (Cosine, Pearson, Euclidean, Manhattan).
    
    Returns:
        Dict with similarity score.
    """
    import os
    import torch
    
    # Disable torch dynamo to avoid FX tracing compatibility issues
    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    os.environ['TORCHDYNAMO_DISABLE'] = '1'
    if hasattr(torch, '_dynamo'):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.reset()
    
    from model.Ouroboros import Ouroboros
    from utils.chem import check_smiles_validity
    
    # Validate SMILES
    smiles1_valid = check_smiles_validity(smiles1)
    smiles2_valid = check_smiles_validity(smiles2)
    
    if smiles1_valid == 'smiles_unvaild':
        raise ValueError(f"Invalid SMILES: {smiles1}")
    if smiles2_valid == 'smiles_unvaild':
        raise ValueError(f"Invalid SMILES: {smiles2}")
    
    # Load encoder (without generator for faster loading)
    encoder = Ouroboros(
        model_name=model_path,
        batch_size=128,
        predictor_info={},
        generator=False
    )
    
    # Calculate similarity
    result = encoder.predict_similarity(
        [smiles1_valid],
        [smiles2_valid],
        as_pandas=False,
        similarity_metrics=[metric]
    )
    
    similarity = float(result[metric][0])
    
    return {
        "smiles1": smiles1_valid,
        "smiles2": smiles2_valid,
        "similarity": similarity,
        "metric": metric
    }


def batch_similarity(
    query_smiles: str,
    target_smiles_list: List[str],
    fingerprint: str = "morgan",
    top_k: int = 10,
    model_path: Optional[str] = None
) -> Dict:
    """
    Calculate similarity of one query molecule against multiple targets.
    
    Args:
        query_smiles: Query molecule SMILES.
        target_smiles_list: List of target SMILES strings.
        fingerprint: Fingerprint type ("morgan", "rdkit", "maccs", "ouroboros").
        top_k: Return top K most similar molecules.
        model_path: Path to Ouroboros model (for ouroboros fingerprint).
    
    Returns:
        Dict with ranked similarity results.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, MACCSkeys, RDKFingerprint
    from rdkit import DataStructs
    import numpy as np
    
    # Parse query
    query_mol = Chem.MolFromSmiles(query_smiles)
    if query_mol is None:
        return {"error": f"Invalid query SMILES: {query_smiles}"}
    
    query_canonical = Chem.MolToSmiles(query_mol)
    
    # Handle Ouroboros encoding
    if fingerprint.lower() == "ouroboros":
        return _batch_similarity_ouroboros(query_smiles, target_smiles_list, top_k, model_path)
    
    # Generate query fingerprint
    fp_type = fingerprint.lower()
    if fp_type == "morgan":
        query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
    elif fp_type == "rdkit":
        query_fp = RDKFingerprint(query_mol)
    elif fp_type == "maccs":
        query_fp = MACCSkeys.GenMACCSKeys(query_mol)
    else:
        query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
    
    # Calculate similarities
    results = []
    invalid_count = 0
    
    for smiles in target_smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid_count += 1
            continue
        
        try:
            if fp_type == "morgan":
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            elif fp_type == "rdkit":
                fp = RDKFingerprint(mol)
            elif fp_type == "maccs":
                fp = MACCSkeys.GenMACCSKeys(mol)
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            
            sim = DataStructs.TanimotoSimilarity(query_fp, fp)
            results.append({
                "smiles": Chem.MolToSmiles(mol),
                "similarity": float(sim)
            })
        except:
            invalid_count += 1
            continue
    
    # Sort by similarity
    results.sort(key=lambda x: x["similarity"], reverse=True)
    
    return {
        "query_smiles": query_canonical,
        "total_targets": len(target_smiles_list),
        "valid_targets": len(results),
        "invalid_targets": invalid_count,
        "results": results[:top_k],
        "top_matches": results[:top_k],
        "fingerprint": fingerprint,
        "metric": "tanimoto"
    }


def _batch_similarity_ouroboros(
    query_smiles: str,
    target_smiles_list: List[str],
    top_k: int = 10,
    model_path: Optional[str] = None
) -> Dict:
    """
    Calculate similarity using Ouroboros neural embeddings.
    """
    import sys
    import os
    from pathlib import Path
    import numpy as np
    from rdkit import Chem
    
    # Disable torch dynamo to avoid FX tracing compatibility issues
    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    os.environ['TORCHDYNAMO_DISABLE'] = '1'
    import torch
    if hasattr(torch, '_dynamo'):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.reset()
    
    # Get model path
    if model_path is None:
        from ouroboros_agent.config import get_config
        config = get_config()
        model_path = str(config.get_model_path())
    
    # Add ouroboros to path
    sys.path.insert(0, str(Path(model_path).parent.parent / "ouroboros"))
    
    try:
        from model.Ouroboros import Ouroboros
        
        # Create Ouroboros model
        ouroboros_model = Ouroboros(
            model_name=model_path,
            batch_size=128,
            predictor_info={},
            driver=None,
            mol4seed=True,
            driver_params={}
        )
        
        # Validate query
        query_mol = Chem.MolFromSmiles(query_smiles)
        if query_mol is None:
            return {"error": f"Invalid query SMILES: {query_smiles}"}
        query_canonical = Chem.MolToSmiles(query_mol)
        
        # Encode query
        query_encoding = ouroboros_model.encode([query_canonical])
        if query_encoding is None or len(query_encoding) == 0:
            return {"error": "Failed to encode query molecule"}
        # Convert to numpy (handle CUDA tensors with gradients)
        if hasattr(query_encoding, 'detach'):
            query_encoding = query_encoding.detach().cpu().numpy()
        elif hasattr(query_encoding, 'cpu'):
            query_encoding = query_encoding.cpu().numpy()
        elif hasattr(query_encoding[0], 'detach'):
            query_encoding = np.array([v.detach().cpu().numpy() for v in query_encoding])
        query_vec = query_encoding[0]
        
        # Encode targets in batches
        valid_targets = []
        for smiles in target_smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                valid_targets.append(Chem.MolToSmiles(mol))
        
        if not valid_targets:
            return {"error": "No valid target molecules"}
        
        # Encode targets in batches to avoid OOM
        batch_size = 512  # Process 512 molecules at a time
        all_target_encodings = []
        
        for i in range(0, len(valid_targets), batch_size):
            batch = valid_targets[i:i+batch_size]
            try:
                batch_encodings = ouroboros_model.encode(batch)
                if batch_encodings is None:
                    continue
                # Convert to numpy (handle CUDA tensors with gradients)
                if hasattr(batch_encodings, 'detach'):
                    batch_encodings = batch_encodings.detach().cpu().numpy()
                elif hasattr(batch_encodings, 'cpu'):
                    batch_encodings = batch_encodings.cpu().numpy()
                elif hasattr(batch_encodings[0], 'detach'):
                    batch_encodings = np.array([v.detach().cpu().numpy() for v in batch_encodings])
                all_target_encodings.append(batch_encodings)
            except Exception as batch_error:
                # Log but continue with other batches
                import logging
                logging.warning(f"Batch {i//batch_size} encoding failed: {batch_error}")
                continue
            
            # Clear CUDA cache periodically
            if i % (batch_size * 10) == 0:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        if not all_target_encodings:
            return {"error": "Failed to encode any target molecules"}
        
        target_encodings = np.vstack(all_target_encodings)
        
        # Adjust valid_targets to match encoded targets
        # (some batches may have failed)
        encoded_count = target_encodings.shape[0]
        valid_targets = valid_targets[:encoded_count]
        
        # Calculate cosine similarities
        results = []
        for i, (smiles, vec) in enumerate(zip(valid_targets, target_encodings)):
            # Cosine similarity
            sim = np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec) + 1e-8)
            results.append({
                "smiles": smiles,
                "similarity": float(sim)
            })
        
        # Sort by similarity
        results.sort(key=lambda x: x["similarity"], reverse=True)
        
        return {
            "query_smiles": query_canonical,
            "total_targets": len(target_smiles_list),
            "valid_targets": len(valid_targets),
            "invalid_targets": len(target_smiles_list) - len(valid_targets),
            "results": results[:top_k],
            "top_matches": results[:top_k],
            "fingerprint": "ouroboros",
            "metric": "cosine"
        }
        
    except Exception as e:
        import traceback
        return {"error": f"Ouroboros encoding failed: {str(e)}\n{traceback.format_exc()}"}


def similarity_matrix(
    smiles_list: List[str],
    fingerprint: str = "morgan"
) -> Dict:
    """
    Calculate pairwise similarity matrix for a list of molecules.
    
    Args:
        smiles_list: List of SMILES strings.
        fingerprint: Fingerprint type.
    
    Returns:
        Dict with similarity matrix and statistics.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import DataStructs
    import numpy as np
    
    # Parse molecules and generate fingerprints
    molecules = []
    valid_smiles = []
    fingerprints = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            molecules.append(mol)
            valid_smiles.append(Chem.MolToSmiles(mol))
            fingerprints.append(
                AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            )
    
    n = len(fingerprints)
    if n < 2:
        return {"error": "Need at least 2 valid molecules"}
    
    # Calculate pairwise similarities
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            sim = DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
            matrix[i, j] = sim
            matrix[j, i] = sim
    
    # Statistics (excluding diagonal)
    off_diagonal = matrix[np.triu_indices(n, k=1)]
    
    return {
        "smiles": valid_smiles,
        "num_molecules": n,
        "invalid_count": len(smiles_list) - n,
        "matrix": matrix.tolist(),
        "statistics": {
            "mean_similarity": float(np.mean(off_diagonal)),
            "std_similarity": float(np.std(off_diagonal)),
            "min_similarity": float(np.min(off_diagonal)),
            "max_similarity": float(np.max(off_diagonal)),
            "median_similarity": float(np.median(off_diagonal))
        },
        "fingerprint": fingerprint,
        "metric": "tanimoto"
    }


def diversity_analysis(
    smiles_list: List[str],
    fingerprint: str = "morgan",
    cluster_threshold: float = 0.4
) -> Dict:
    """
    Analyze chemical diversity of a molecule set.
    
    Args:
        smiles_list: List of SMILES strings.
        fingerprint: Fingerprint type.
        cluster_threshold: Tanimoto threshold for clustering.
    
    Returns:
        Dict with diversity metrics and clustering.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import DataStructs
    from rdkit.ML.Cluster import Butina
    import numpy as np
    
    # Parse molecules
    molecules = []
    valid_smiles = []
    fingerprints = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            molecules.append(mol)
            valid_smiles.append(Chem.MolToSmiles(mol))
            fingerprints.append(
                AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            )
    
    n = len(fingerprints)
    if n < 2:
        return {"error": "Need at least 2 valid molecules"}
    
    # Calculate distance matrix for clustering
    dists = []
    for i in range(1, n):
        for j in range(0, i):
            dist = 1 - DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
            dists.append(dist)
    
    # Butina clustering
    clusters = Butina.ClusterData(dists, n, cluster_threshold, isDistData=True)
    
    # Calculate average pairwise distance
    avg_distance = sum(dists) / len(dists) if dists else 0
    
    # Cluster statistics
    cluster_sizes = [len(c) for c in clusters]
    
    return {
        "num_molecules": n,
        "invalid_count": len(smiles_list) - n,
        "num_clusters": len(clusters),
        "largest_cluster": max(cluster_sizes),
        "singletons": sum(1 for c in clusters if len(c) == 1),
        "avg_cluster_size": sum(cluster_sizes) / len(clusters) if clusters else 0,
        "avg_distance": float(avg_distance),
        "diversity_score": float(avg_distance),  # Higher = more diverse
        "cluster_threshold": cluster_threshold,
        "cluster_assignments": [
            {"cluster": i, "smiles": valid_smiles[idx]}
            for i, cluster in enumerate(clusters)
            for idx in cluster
        ][:100],  # Limit output size
        "fingerprint": fingerprint
    }


def pharm_profiler_screening(
    model_path: str,
    compound_library_path: str,
    profile_path: str,
    job_name: str = "virtual_screening",
    smiles_column: str = "SMILES",
    label_column: str = "Target",
    probe_cluster: bool = True,
    flooding: float = 0.5,
    keep_top: int = 1000,
    similarity_metrics: str = "Cosine",
    standardize: bool = False,
    output_dir: Optional[str] = None
) -> Dict:
    """
    Perform ligand-based virtual screening using Ouroboros encoding.
    
    This function uses PharmProfiler to search for molecules with specific 
    pharmacological profiles in compound libraries.
    
    Args:
        model_path: Path to Ouroboros model directory.
        compound_library_path: Path to compound library CSV file.
        profile_path: Path to pharmacological profile CSV file.
            The profile CSV should have SMILES and Label/Target/Weight columns.
            Positive weights indicate active compounds, negative weights indicate 
            inactive compounds or those causing side effects.
        job_name: Name for this screening job.
        smiles_column: Name of the SMILES column in both profile and library.
        label_column: Name of the label/weight column in profile (Target, Label, etc.).
        probe_cluster: Whether to cluster probes with the same target/label.
            If True, compounds within the same cluster will be compared individually
            and the highest similarity score will be taken.
        flooding: Similarity threshold for flooding (0.0-1.0).
        keep_top: Number of top compounds to keep in results.
        similarity_metrics: Similarity metric to use (Cosine, etc.).
        standardize: Whether to standardize SMILES before processing.
        output_dir: Directory to save results. If None, uses current directory.
    
    Returns:
        Dict containing:
            - results_path: Path to the results CSV file
            - num_compounds: Number of compounds in library
            - num_results: Number of results returned
            - top_scores: List of top similarity scores
    
    Example:
        >>> result = pharm_profiler_screening(
        ...     model_path="models/Ouroboros_M1c",
        ...     compound_library_path="datasets/commercial.csv",
        ...     profile_path="my_profile.csv",
        ...     label_column="Target",
        ...     keep_top=500
        ... )
    """
    from model.Ouroboros import Ouroboros
    from utils.chem import gen_standardize_smiles, check_smiles_validity, is_valid_smiles
    
    # Validate paths
    model_path = Path(model_path)
    compound_library_path = Path(compound_library_path)
    profile_path = Path(profile_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if not compound_library_path.exists():
        raise FileNotFoundError(f"Compound library not found: {compound_library_path}")
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile file not found: {profile_path}")
    
    output_dir = Path(output_dir) if output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load encoder
    encoder = Ouroboros(
        model_name=str(model_path),
        batch_size=128,
        predictor_info={},
        generator=False
    )
    
    # Read and prepare profile
    profile_data = pd.read_csv(profile_path)
    
    if standardize:
        profile_data[smiles_column] = profile_data[smiles_column].apply(
            lambda x: gen_standardize_smiles(x, kekule=False)
        )
    else:
        profile_data[smiles_column] = profile_data[smiles_column].apply(
            lambda x: check_smiles_validity(x)
        )
    profile_data = profile_data[profile_data[smiles_column] != 'smiles_unvaild']
    
    # Build probes dictionary
    probes_dict = {}
    if label_column in profile_data.columns:
        # Group by label/target
        for label_value in profile_data[label_column].unique():
            group = profile_data[profile_data[label_column] == label_value]
            smiles_list = group[smiles_column].tolist()
            # Check for weight column
            if 'Weight' in group.columns:
                weight = group['Weight'].iloc[0]
            elif 'Label' in group.columns and label_column != 'Label':
                weight = group['Label'].iloc[0]
            else:
                weight = 1.0
            probes_dict[str(label_value)] = {
                'smiles': smiles_list,
                'weight': float(weight)
            }
    else:
        # Use all as single probe
        smiles_list = profile_data[smiles_column].tolist()
        probes_dict['probe'] = {
            'smiles': smiles_list,
            'weight': 1.0
        }
    
    # Read compound library
    compound_library = pd.read_csv(compound_library_path)
    
    if standardize:
        compound_library[smiles_column] = compound_library[smiles_column].apply(
            lambda x: gen_standardize_smiles(x, kekule=False)
        )
    else:
        compound_library[smiles_column] = compound_library[smiles_column].apply(
            lambda x: check_smiles_validity(x)
        )
    compound_library = compound_library[compound_library[smiles_column] != 'smiles_unvaild']
    compound_library = compound_library.drop_duplicates(subset=[smiles_column], keep='first')
    compound_library = compound_library.reset_index(drop=True)
    
    num_compounds = len(compound_library)
    print(f"NOTE: the compound library contains {num_compounds} compounds.")
    
    # Create feature database
    database = encoder.create_database(
        compound_library,
        smiles_column=smiles_column,
        worker_num=3
    )
    gc.collect()
    
    # Perform screening
    res_columns = [x for x in database.columns if x != 'features']
    total_res = database[res_columns].copy()
    
    score_list = []
    for name, probe in probes_dict.items():
        print(f"NOTE: using {name} as the probe...")
        probe_list = probe['smiles']
        weight = probe['weight']
        
        if probe_cluster:
            probe_res = encoder.virtual_screening(
                probe_list,
                database,
                input_with_features=True,
                smiles_column=smiles_column,
                return_all_col=False,
                similarity_metrics=[similarity_metrics],
                worker_num=24
            )
            probe_res.sort_values(similarity_metrics, ascending=False, inplace=True)
            probe_res.drop_duplicates(subset=[smiles_column], keep='first', inplace=True)
            probe_res = probe_res[[smiles_column, similarity_metrics]]
            probe_res.columns = [smiles_column, f'{name}_score']
        else:
            # Average across all probes
            all_scores = []
            for smiles in probe_list:
                single_res = encoder.virtual_screening(
                    [smiles],
                    database,
                    input_with_features=True,
                    smiles_column=smiles_column,
                    return_all_col=False,
                    similarity_metrics=[similarity_metrics],
                    worker_num=24
                )
                all_scores.append(single_res[similarity_metrics].values)
            
            import numpy as np
            avg_scores = np.mean(all_scores, axis=0)
            probe_res = database[[smiles_column]].copy()
            probe_res[f'{name}_score'] = avg_scores
        
        # Apply weight and flooding
        probe_res[f'{name}_weighted'] = probe_res[f'{name}_score'].apply(
            lambda x: (x - flooding) * weight if x > flooding else 0
        )
        
        total_res = total_res.merge(probe_res, on=smiles_column, how='left')
        score_list.append(f'{name}_weighted')
    
    gc.collect()
    
    # Calculate total score
    total_res['TotalScore'] = total_res[score_list].sum(axis=1)
    total_res.sort_values('TotalScore', ascending=False, inplace=True)
    
    # Keep top results
    results = total_res.head(keep_top).reset_index(drop=True)
    
    # Save results
    results_path = output_dir / f"{job_name}_screening_results.csv"
    results.to_csv(results_path, index=False)
    
    return {
        "results_path": str(results_path),
        "num_compounds": num_compounds,
        "num_results": len(results),
        "top_scores": results['TotalScore'].head(10).tolist(),
        "status": "success"
    }
