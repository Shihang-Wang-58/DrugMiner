"""
Boltz2 Binding Affinity Prediction Module.

This module integrates Boltz2 for protein-ligand binding affinity prediction,
supporting virtual screening workflows.
"""

import os
import sys
import json
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass
import yaml

# Bundled software is resolved from the relocated DrugMiner root.
DRUGMINER_ROOT = Path(os.environ.get("DRUGMINER_ROOT", Path(__file__).resolve().parents[3]))
BOLTZ_PATH = Path(os.environ.get("BOLTZ_PATH", DRUGMINER_ROOT / "external" / "boltz"))
BOLTZ2_PYTHON = os.environ.get("BOLTZ2_PYTHON") or os.environ.get("BOLTZ_PYTHON") or sys.executable

if BOLTZ_PATH.exists():
    sys.path.insert(0, str(BOLTZ_PATH / "src"))
    print(f"✅ Boltz found at: {BOLTZ_PATH}")
    print(f"✅ Boltz2 Python: {BOLTZ2_PYTHON}")
else:
    print(f"⚠️ Boltz not found at: {BOLTZ_PATH}")


@dataclass
class AffinityResult:
    """Result of affinity prediction."""
    smiles: str
    affinity_pred_value: float  # log10(IC50) in μM, lower = stronger binding
    affinity_probability_binary: float  # 0-1, probability of being a binder
    pIC50_kcal_mol: Optional[float] = None  # Converted to kcal/mol
    confidence_score: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "smiles": self.smiles,
            "affinity_pred_value": self.affinity_pred_value,
            "affinity_probability_binary": self.affinity_probability_binary,
            "pIC50_kcal_mol": self.pIC50_kcal_mol,
            "confidence_score": self.confidence_score,
            "error": self.error
        }


def convert_to_pIC50_kcal(affinity_pred_value: float) -> float:
    """
    Convert Boltz2 affinity prediction to pIC50 in kcal/mol.
    
    Formula: pIC50 = (6 - y) * 1.364
    where y is the model's prediction (log10(IC50) in μM)
    """
    return (6 - affinity_pred_value) * 1.364


def create_affinity_yaml(
    protein_sequence: str,
    ligand_smiles: str,
    protein_id: str = "A",
    ligand_id: str = "B",
    output_path: Optional[Path] = None
) -> Path:
    """
    Create a YAML input file for Boltz2 affinity prediction.
    
    Args:
        protein_sequence: Protein amino acid sequence
        ligand_smiles: Ligand SMILES string
        protein_id: Chain ID for protein
        ligand_id: Chain ID for ligand
        output_path: Optional output path for YAML file
    
    Returns:
        Path to the created YAML file
    """
    yaml_content = {
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": protein_id,
                    "sequence": protein_sequence
                }
            },
            {
                "ligand": {
                    "id": ligand_id,
                    "smiles": ligand_smiles
                }
            }
        ],
        "properties": [
            {
                "affinity": {
                    "binder": ligand_id
                }
            }
        ]
    }
    
    if output_path is None:
        fd, path = tempfile.mkstemp(suffix=".yaml")
        os.close(fd)
        output_path = Path(path)
    
    with open(output_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    return output_path


def predict_affinity(
    protein_sequence: str,
    ligand_smiles: str,
    use_msa_server: bool = True,
    recycling_steps: int = 3,
    diffusion_samples: int = 1,
    diffusion_samples_affinity: int = 5,
    output_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device: str = "gpu",
    timeout: int = 600
) -> AffinityResult:
    """
    Predict binding affinity using Boltz2.
    
    Args:
        protein_sequence: Protein amino acid sequence
        ligand_smiles: Ligand SMILES string
        use_msa_server: Whether to use MSA server for sequence alignment
        recycling_steps: Number of recycling steps
        diffusion_samples: Number of structure diffusion samples
        diffusion_samples_affinity: Number of diffusion samples for affinity
        output_dir: Directory to save results
        cache_dir: Cache directory for models
        device: Device to use (gpu, cpu)
        timeout: Timeout in seconds
    
    Returns:
        AffinityResult with prediction
    """
    try:
        # Create temporary directory for this prediction
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Create input YAML
            input_yaml = create_affinity_yaml(
                protein_sequence=protein_sequence,
                ligand_smiles=ligand_smiles,
                output_path=tmpdir / "input.yaml"
            )
            
            # Build boltz command
            # Use boltz2 conda environment python (not current python)
            boltz2_python = BOLTZ2_PYTHON
            if BOLTZ_PATH.exists() and (BOLTZ_PATH / "src" / "boltz" / "main.py").exists():
                # Use local boltz installation with boltz2 conda python
                cmd = [
                    boltz2_python, str(BOLTZ_PATH / "src" / "boltz" / "main.py"), "predict",
                    str(input_yaml),
                    "--out_dir", str(output_dir or tmpdir),
                    "--accelerator", device,
                    "--recycling_steps", str(recycling_steps),
                    "--diffusion_samples", str(diffusion_samples),
                    "--diffusion_samples_affinity", str(diffusion_samples_affinity),
                ]
            else:
                # Try as installed module with boltz2 conda python
                cmd = [
                    boltz2_python, "-m", "boltz", "predict",
                    str(input_yaml),
                    "--out_dir", str(output_dir or tmpdir),
                    "--accelerator", device,
                    "--recycling_steps", str(recycling_steps),
                    "--diffusion_samples", str(diffusion_samples),
                    "--diffusion_samples_affinity", str(diffusion_samples_affinity),
                ]
            
            if use_msa_server:
                cmd.append("--use_msa_server")
            
            if cache_dir:
                cmd.extend(["--cache", cache_dir])
            
            # Run boltz
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(BOLTZ_PATH) if BOLTZ_PATH.exists() else None
            )
            
            if result.returncode != 0:
                return AffinityResult(
                    smiles=ligand_smiles,
                    affinity_pred_value=0.0,
                    affinity_probability_binary=0.0,
                    error=f"Boltz2 failed: {result.stderr[:500]}"
                )
            
            # Parse affinity results
            out_path = Path(output_dir or tmpdir)
            affinity_file = list(out_path.glob("predictions/*/affinity_*.json"))
            
            if not affinity_file:
                return AffinityResult(
                    smiles=ligand_smiles,
                    affinity_pred_value=0.0,
                    affinity_probability_binary=0.0,
                    error="No affinity output found"
                )
            
            with open(affinity_file[0], 'r') as f:
                affinity_data = json.load(f)
            
            # Parse confidence
            confidence_file = list(out_path.glob("predictions/*/confidence_*.json"))
            confidence_score = None
            if confidence_file:
                with open(confidence_file[0], 'r') as f:
                    conf_data = json.load(f)
                    confidence_score = conf_data.get("confidence_score")
            
            affinity_value = affinity_data.get("affinity_pred_value", 0.0)
            
            return AffinityResult(
                smiles=ligand_smiles,
                affinity_pred_value=affinity_value,
                affinity_probability_binary=affinity_data.get("affinity_probability_binary", 0.0),
                pIC50_kcal_mol=convert_to_pIC50_kcal(affinity_value),
                confidence_score=confidence_score
            )
            
    except subprocess.TimeoutExpired:
        return AffinityResult(
            smiles=ligand_smiles,
            affinity_pred_value=0.0,
            affinity_probability_binary=0.0,
            error=f"Prediction timed out after {timeout}s"
        )
    except Exception as e:
        return AffinityResult(
            smiles=ligand_smiles,
            affinity_pred_value=0.0,
            affinity_probability_binary=0.0,
            error=str(e)
        )


def batch_predict_affinity(
    protein_sequence: str,
    ligand_smiles_list: List[str],
    use_msa_server: bool = True,
    recycling_steps: int = 3,
    diffusion_samples: int = 1,
    diffusion_samples_affinity: int = 5,
    output_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device: str = "gpu",
    timeout_per_ligand: int = 300,
    max_workers: int = 1
) -> List[AffinityResult]:
    """
    Batch predict binding affinity for multiple ligands against a single protein.
    
    Args:
        protein_sequence: Protein amino acid sequence
        ligand_smiles_list: List of ligand SMILES strings
        use_msa_server: Whether to use MSA server
        recycling_steps: Number of recycling steps
        diffusion_samples: Number of structure diffusion samples
        diffusion_samples_affinity: Number of diffusion samples for affinity
        output_dir: Directory to save results
        cache_dir: Cache directory for models
        device: Device to use
        timeout_per_ligand: Timeout per ligand in seconds
        max_workers: Number of parallel workers (currently sequential)
    
    Returns:
        List of AffinityResult for each ligand
    """
    results = []
    
    # Create batch input directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_dir = tmpdir / "inputs"
        input_dir.mkdir()
        
        # Create YAML for each ligand
        for i, smiles in enumerate(ligand_smiles_list):
            create_affinity_yaml(
                protein_sequence=protein_sequence,
                ligand_smiles=smiles,
                output_path=input_dir / f"ligand_{i:04d}.yaml"
            )
        
        # Build boltz command for batch
        out_dir = Path(output_dir) if output_dir else tmpdir / "output"
        out_dir.mkdir(exist_ok=True)
        
        # Debug BOLTZ_PATH
        print(f"🔍 BOLTZ_PATH: {BOLTZ_PATH}")
        print(f"🔍 BOLTZ_PATH exists: {BOLTZ_PATH.exists()}")
        main_py_path = BOLTZ_PATH / "src" / "boltz" / "main.py"
        print(f"🔍 main.py path: {main_py_path}")
        print(f"🔍 main.py exists: {main_py_path.exists()}")
        print(f"🔍 BOLTZ2_PYTHON: {BOLTZ2_PYTHON}")
        
        # Use boltz2 conda environment python
        boltz2_python = BOLTZ2_PYTHON
        
        # If boltz is installed locally, use it directly; otherwise try as module
        if BOLTZ_PATH.exists() and main_py_path.exists():
            cmd = [
                boltz2_python, str(BOLTZ_PATH / "src" / "boltz" / "main.py"), "predict",
                str(input_dir),
                "--out_dir", str(out_dir),
                "--accelerator", device,
                "--recycling_steps", str(recycling_steps),
                "--diffusion_samples", str(diffusion_samples),
                "--diffusion_samples_affinity", str(diffusion_samples_affinity),
            ]
        else:
            cmd = [
                boltz2_python, "-m", "boltz", "predict",
                str(input_dir),
                "--out_dir", str(out_dir),
                "--accelerator", device,
                "--recycling_steps", str(recycling_steps),
                "--diffusion_samples", str(diffusion_samples),
                "--diffusion_samples_affinity", str(diffusion_samples_affinity),
            ]
        
        if use_msa_server:
            cmd.append("--use_msa_server")
        
        if cache_dir:
            cmd.extend(["--cache", cache_dir])
        
        print(f"🔬 Running Boltz batch prediction: {' '.join(cmd)}")
        
        try:
            # Run boltz on batch
            total_timeout = timeout_per_ligand * len(ligand_smiles_list)
            print(f"⏱️ Timeout: {total_timeout}s for {len(ligand_smiles_list)} ligands")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=total_timeout,
                cwd=str(BOLTZ_PATH) if BOLTZ_PATH.exists() else None
            )
            
            print(f"📝 Boltz returncode: {result.returncode}")
            if result.stdout:
                print(f"📝 Boltz stdout: {result.stdout[:500]}")
            if result.stderr:
                print(f"⚠️ Boltz stderr: {result.stderr[:500]}")
            
            if result.returncode != 0:
                # Return errors for all
                error_msg = result.stderr[:200] if result.stderr else "Unknown error"
                print(f"❌ Batch prediction failed: {error_msg}")
                return [
                    AffinityResult(
                        smiles=s,
                        affinity_pred_value=0.0,
                        affinity_probability_binary=0.0,
                        error=f"Batch prediction failed: {error_msg}"
                    )
                    for s in ligand_smiles_list
                ]
            
            # Parse results for each ligand
            print(f"✅ Parsing results from {out_dir}")
            for i, smiles in enumerate(ligand_smiles_list):
                ligand_name = f"ligand_{i:04d}"
                affinity_files = list(out_dir.glob(f"predictions/{ligand_name}/affinity_*.json"))
                
                if affinity_files:
                    with open(affinity_files[0], 'r') as f:
                        affinity_data = json.load(f)
                    
                    affinity_value = affinity_data.get("affinity_pred_value", 0.0)
                    
                    # Parse confidence
                    conf_files = list(out_dir.glob(f"predictions/{ligand_name}/confidence_*.json"))
                    confidence_score = None
                    if conf_files:
                        with open(conf_files[0], 'r') as f:
                            conf_data = json.load(f)
                            confidence_score = conf_data.get("confidence_score")
                    
                    results.append(AffinityResult(
                        smiles=smiles,
                        affinity_pred_value=affinity_value,
                        affinity_probability_binary=affinity_data.get("affinity_probability_binary", 0.0),
                        pIC50_kcal_mol=convert_to_pIC50_kcal(affinity_value),
                        confidence_score=confidence_score
                    ))
                else:
                    results.append(AffinityResult(
                        smiles=smiles,
                        affinity_pred_value=0.0,
                        affinity_probability_binary=0.0,
                        error="No affinity output found"
                    ))
                    
        except subprocess.TimeoutExpired:
            return [
                AffinityResult(
                    smiles=s,
                    affinity_pred_value=0.0,
                    affinity_probability_binary=0.0,
                    error="Batch prediction timed out"
                )
                for s in ligand_smiles_list
            ]
        except Exception as e:
            return [
                AffinityResult(
                    smiles=s,
                    affinity_pred_value=0.0,
                    affinity_probability_binary=0.0,
                    error=str(e)
                )
                for s in ligand_smiles_list
            ]
    
    return results


def rank_ligands_by_affinity(
    results: List[AffinityResult],
    sort_by: str = "affinity_pred_value",
    ascending: bool = True
) -> List[AffinityResult]:
    """
    Rank ligands by affinity prediction.
    
    Args:
        results: List of AffinityResult
        sort_by: Field to sort by (affinity_pred_value or affinity_probability_binary)
        ascending: Sort ascending (True for affinity_pred_value, lower is better)
    
    Returns:
        Sorted list of AffinityResult
    """
    # Filter out errors
    valid_results = [r for r in results if r.error is None]
    error_results = [r for r in results if r.error is not None]
    
    # Sort valid results
    if sort_by == "affinity_probability_binary":
        valid_results.sort(key=lambda x: x.affinity_probability_binary, reverse=not ascending)
    else:
        valid_results.sort(key=lambda x: x.affinity_pred_value, reverse=not ascending)
    
    return valid_results + error_results


def check_boltz_installation() -> Dict[str, Any]:
    """
    Check if Boltz2 is properly installed and available.
    
    Returns:
        Dictionary with installation status
    """
    result = {
        "installed": False,
        "version": None,
        "path": None,
        "cuda_available": False,
        "error": None
    }
    
    # Method 1: Try to run boltz CLI command
    try:
        cli_result = subprocess.run(
            ["boltz", "--version"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if cli_result.returncode == 0:
            result["installed"] = True
            result["version"] = cli_result.stdout.strip() or "available via CLI"
            result["path"] = "CLI"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    except Exception:
        pass
    
    # Method 2: Try to import boltz as module
    if not result["installed"]:
        try:
            import boltz
            result["installed"] = True
            result["path"] = str(Path(boltz.__file__).parent)
            
            try:
                from boltz import __version__
                result["version"] = __version__
            except:
                result["version"] = "unknown"
                
        except ImportError:
            pass
        except Exception:
            pass
    
    # Method 3: Check if local boltz directory exists
    if not result["installed"]:
        if BOLTZ_PATH.exists() and (BOLTZ_PATH / "src" / "boltz").exists():
            result["installed"] = True
            result["path"] = str(BOLTZ_PATH)
            result["version"] = "local installation"
    
    # Check CUDA availability
    if result["installed"]:
        try:
            import torch
            result["cuda_available"] = torch.cuda.is_available()
        except:
            pass
    else:
        result["error"] = "Boltz2 not found. Please install via: pip install boltz"
    
    return result
