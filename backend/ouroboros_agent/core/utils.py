"""
Utility functions for Ouroboros Agent.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, List, Union, Tuple
import pandas as pd
import numpy as np

# Add ouroboros to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ouroboros"))


def validate_smiles(smiles: str) -> Dict:
    """
    Validate a SMILES string and return information about the molecule.
    
    Args:
        smiles: SMILES string to validate.
    
    Returns:
        Dict containing:
            - valid: Whether the SMILES is valid
            - canonical_smiles: Canonical SMILES if valid
            - error: Error message if invalid
            - mol_weight: Molecular weight if valid
            - num_atoms: Number of atoms if valid
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return {
            "valid": False,
            "canonical_smiles": None,
            "error": "SMILES is required",
            "mol_weight": None,
            "num_atoms": None,
        }
    smiles = smiles.strip()

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        
        mol = Chem.MolFromSmiles(smiles)
        
        if mol is None:
            return {
                "valid": False,
                "canonical_smiles": None,
                "error": "Failed to parse SMILES",
                "mol_weight": None,
                "num_atoms": None
            }
        
        canonical = Chem.MolToSmiles(mol, canonical=True)
        mol_weight = Descriptors.MolWt(mol)
        num_atoms = mol.GetNumAtoms()
        
        return {
            "valid": True,
            "canonical_smiles": canonical,
            "error": None,
            "mol_weight": float(mol_weight),
            "num_atoms": num_atoms
        }
        
    except Exception as e:
        return {
            "valid": False,
            "canonical_smiles": None,
            "error": str(e),
            "mol_weight": None,
            "num_atoms": None
        }


def partition_dataset(
    dataset_path: str,
    output_prefix: str,
    smiles_column: str = "SMILES",
    label_column: str = "Label",
    test_ratio: float = 0.3,
    valid_ratio: float = 0.1,
    method: str = "skeleton",
    output_dir: Optional[str] = None,
    random_seed: int = 1207
) -> Dict:
    """
    Partition a dataset into train/valid/test splits.
    
    This function performs scaffold-based or fingerprint clustering-based
    dataset splitting to ensure proper evaluation of molecular models.
    
    Args:
        dataset_path: Path to the dataset CSV file.
        output_prefix: Prefix for output filenames.
        smiles_column: Name of the SMILES column.
        label_column: Name of the label column.
        test_ratio: Fraction of data for test set (default 0.3).
        valid_ratio: Fraction of training data for validation (default 0.1).
        method: Splitting method:
            - "skeleton": Split by molecular skeleton.
            - "CombineFP": Split by combined fingerprints.
            - "MACCS": Split by MACCS fingerprints.
            - "ECFP4": Split by ECFP4 fingerprints.
            - "ECFP4:AtomPairs": Combine multiple fingerprint types (colon-separated).
        output_dir: Directory to save output files. If None, uses current directory.
        random_seed: Random seed for reproducibility.
    
    Returns:
        Dict containing:
            - train_path: Path to training set CSV
            - valid_path: Path to validation set CSV
            - test_path: Path to test set CSV
            - train_size: Number of training samples
            - valid_size: Number of validation samples
            - test_size: Number of test samples
            - method: Splitting method used
    
    Example:
        >>> result = partition_dataset(
        ...     dataset_path="molecules.csv",
        ...     output_prefix="molecules_skeleton",
        ...     method="skeleton"
        ... )
    """
    from utils.chem import gen_standardize_smiles, get_skeleton
    from utils.fingerprint import Fingerprint
    from utils.metrics import cluster_models
    
    np.random.seed(random_seed)
    
    # Validate paths
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    output_dir = Path(output_dir) if output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    dataset = pd.read_csv(dataset_path)
    original_size = len(dataset)
    print(f"NOTE: Original dataset size: {original_size}")
    
    # Standardize SMILES
    dataset[smiles_column] = dataset[smiles_column].apply(gen_standardize_smiles)
    dataset = dataset[dataset[smiles_column] != 'smiles_unvaild']
    dataset = dataset.dropna(subset=[smiles_column, label_column], how='any')
    dataset = dataset.reset_index(drop=True)
    
    print(f"NOTE: Processed dataset size: {len(dataset)}")
    
    # Check for binary vs regression
    unique_labels = dataset[label_column].nunique()
    if unique_labels == 2:
        print("NOTE: Binary classification dataset detected.")
    else:
        print(f"NOTE: Regression dataset detected. Label range: [{dataset[label_column].min()}, {dataset[label_column].max()}]")
    
    # Aggregate by SMILES (mean of labels)
    dataset = dataset.groupby(smiles_column).agg({label_column: 'mean'}).reset_index()
    dataset.columns = [smiles_column, label_column]
    print(f"NOTE: Dataset size after deduplication: {len(dataset)}")
    
    # Perform splitting based on method
    if method == "skeleton":
        # Split by molecular skeleton
        dataset['_skeleton'] = dataset[smiles_column].apply(get_skeleton)
        
        skeletons = dataset['_skeleton'].unique().tolist()
        np.random.shuffle(skeletons)
        
        n_test = int(len(skeletons) * test_ratio)
        n_valid = int((len(skeletons) - n_test) * valid_ratio)
        
        test_skeletons = set(skeletons[:n_test])
        valid_skeletons = set(skeletons[n_test:n_test + n_valid])
        train_skeletons = set(skeletons[n_test + n_valid:])
        
        test_data = dataset[dataset['_skeleton'].isin(test_skeletons)]
        valid_data = dataset[dataset['_skeleton'].isin(valid_skeletons)]
        train_data = dataset[dataset['_skeleton'].isin(train_skeletons)]
        
        # Remove helper column
        for df in [train_data, valid_data, test_data]:
            df.drop('_skeleton', axis=1, inplace=True)
            
    else:
        # Split by fingerprint clustering
        fp_types = method.split(':')
        
        # Compute fingerprints
        fp_calc = Fingerprint(fp_types[0] if len(fp_types) == 1 else fp_types)
        fps = dataset[smiles_column].apply(fp_calc.compute).tolist()
        
        # Cluster
        cluster_labels = cluster_models(fps, n_clusters=100)
        dataset['_cluster'] = cluster_labels
        
        clusters = dataset['_cluster'].unique().tolist()
        np.random.shuffle(clusters)
        
        n_test = int(len(clusters) * test_ratio)
        n_valid = int((len(clusters) - n_test) * valid_ratio)
        
        test_clusters = set(clusters[:n_test])
        valid_clusters = set(clusters[n_test:n_test + n_valid])
        train_clusters = set(clusters[n_test + n_valid:])
        
        test_data = dataset[dataset['_cluster'].isin(test_clusters)]
        valid_data = dataset[dataset['_cluster'].isin(valid_clusters)]
        train_data = dataset[dataset['_cluster'].isin(train_clusters)]
        
        # Remove helper column
        for df in [train_data, valid_data, test_data]:
            df.drop('_cluster', axis=1, inplace=True)
    
    # Rename columns to standard names
    train_data.columns = ['SMILES', 'Label']
    valid_data.columns = ['SMILES', 'Label']
    test_data.columns = ['SMILES', 'Label']
    
    # Save files
    train_path = output_dir / f"{output_prefix}_scaffold_train.csv"
    valid_path = output_dir / f"{output_prefix}_scaffold_valid.csv"
    test_path = output_dir / f"{output_prefix}_scaffold_test.csv"
    
    train_data.to_csv(train_path, index=False)
    valid_data.to_csv(valid_path, index=False)
    test_data.to_csv(test_path, index=False)
    
    print(f"NOTE: Train set: {len(train_data)} samples")
    print(f"NOTE: Valid set: {len(valid_data)} samples")
    print(f"NOTE: Test set: {len(test_data)} samples")
    
    return {
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "test_path": str(test_path),
        "train_size": len(train_data),
        "valid_size": len(valid_data),
        "test_size": len(test_data),
        "method": method,
        "status": "success"
    }


def standardize_smiles(smiles: str, kekule: bool = False) -> str:
    """
    Standardize a SMILES string.
    
    Args:
        smiles: Input SMILES string.
        kekule: Whether to kekulize the molecule.
    
    Returns:
        Standardized SMILES or 'smiles_unvaild' if invalid.
    """
    from utils.chem import gen_standardize_smiles
    return gen_standardize_smiles(smiles, kekule=kekule)


def calculate_sa_score(smiles: str) -> Optional[float]:
    """
    Calculate synthetic accessibility score for a molecule.
    
    Args:
        smiles: SMILES string.
    
    Returns:
        SA score (1-10, lower is more synthetically accessible) or None if invalid.
    """
    from utils.chem import cal_SAScore
    try:
        return cal_SAScore(smiles)
    except:
        return None


def batch_validate_smiles(smiles_list: List[str]) -> Dict:
    """
    Validate a batch of SMILES strings.
    
    Args:
        smiles_list: List of SMILES strings.
    
    Returns:
        Dict containing:
            - valid: List of valid SMILES
            - invalid: List of invalid SMILES with error messages
            - valid_count: Number of valid SMILES
            - invalid_count: Number of invalid SMILES
    """
    valid = []
    invalid = []
    
    for smiles in smiles_list:
        result = validate_smiles(smiles)
        if result['valid']:
            valid.append({
                'original': smiles,
                'canonical': result['canonical_smiles'],
                'mol_weight': result['mol_weight'],
                'num_atoms': result['num_atoms']
            })
        else:
            invalid.append({
                'smiles': smiles,
                'error': result['error']
            })
    
    return {
        "status": "success",
        "valid": valid,
        "invalid": invalid,
        "valid_count": len(valid),
        "invalid_count": len(invalid),
        "summary": f"{len(valid)} valid, {len(invalid)} invalid SMILES"
    }


def analyze_molecule(smiles: str, include_image: bool = True) -> Dict:
    """
    Comprehensive molecular analysis with visualization and property calculation.
    
    Args:
        smiles: SMILES string to analyze.
        include_image: Whether to include base64-encoded molecule image.
    
    Returns:
        Dict containing validity, properties, and optional image.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski, QED, rdMolDescriptors, AllChem
        from rdkit.Chem.Draw import MolToImage
        import base64
        from io import BytesIO
        
        mol = Chem.MolFromSmiles(smiles)
        
        if mol is None:
            return {
                "valid": False,
                "error": "Failed to parse SMILES",
                "smiles": smiles
            }
        
        # Canonical SMILES
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        
        # Basic properties
        properties = {
            "molecular_weight": round(Descriptors.MolWt(mol), 2),
            "exact_mass": round(Descriptors.ExactMolWt(mol), 4),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "num_atoms": mol.GetNumAtoms(),
            "num_heavy_atoms": Descriptors.HeavyAtomCount(mol),
            "num_bonds": mol.GetNumBonds(),
        }
        
        # Lipinski's Rule of Five
        properties["logP"] = round(Descriptors.MolLogP(mol), 2)
        properties["TPSA"] = round(Descriptors.TPSA(mol), 2)
        properties["num_h_donors"] = Descriptors.NumHDonors(mol)
        properties["num_h_acceptors"] = Descriptors.NumHAcceptors(mol)
        properties["num_rotatable_bonds"] = Descriptors.NumRotatableBonds(mol)
        properties["lipinski_violations"] = sum([
            properties["molecular_weight"] > 500,
            properties["logP"] > 5,
            properties["num_h_donors"] > 5,
            properties["num_h_acceptors"] > 10
        ])
        
        # Drug-likeness
        try:
            properties["QED"] = round(QED.qed(mol), 3)
        except:
            properties["QED"] = None
        
        # Synthetic Accessibility Score
        try:
            from rdkit.Chem import RDConfig
            import sys
            sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
            import sascorer
            properties["SA_score"] = round(sascorer.calculateScore(mol), 2)
        except:
            try:
                from utils.chem import cal_SAScore
                properties["SA_score"] = round(cal_SAScore(smiles), 2)
            except:
                properties["SA_score"] = None
        
        # Ring information
        properties["num_rings"] = rdMolDescriptors.CalcNumRings(mol)
        properties["num_aromatic_rings"] = rdMolDescriptors.CalcNumAromaticRings(mol)
        properties["num_aliphatic_rings"] = rdMolDescriptors.CalcNumAliphaticRings(mol)
        
        # Fraction of sp3 carbons
        properties["fraction_csp3"] = round(rdMolDescriptors.CalcFractionCSP3(mol), 3)
        
        # Molar refractivity
        properties["molar_refractivity"] = round(Descriptors.MolMR(mol), 2)
        
        # Atom counts
        properties["num_heteroatoms"] = rdMolDescriptors.CalcNumHeteroatoms(mol)
        properties["num_stereocenters"] = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
        
        # Generate image
        image_base64 = None
        if include_image:
            try:
                # Add 2D coordinates
                AllChem.Compute2DCoords(mol)
                img = MolToImage(mol, size=(400, 300))
                buffer = BytesIO()
                img.save(buffer, format='PNG')
                image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            except Exception as e:
                print(f"Warning: Could not generate image: {e}")
        
        return {
            "valid": True,
            "smiles": smiles,
            "canonical_smiles": canonical_smiles,
            "properties": properties,
            "image": image_base64,
            "lipinski_pass": properties["lipinski_violations"] == 0
        }
        
    except Exception as e:
        return {
            "valid": False,
            "error": str(e),
            "smiles": smiles
        }
