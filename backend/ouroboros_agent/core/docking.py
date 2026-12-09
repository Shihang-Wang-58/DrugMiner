"""
Molecular Docking Module - Extensible Architecture

This module provides a unified interface for molecular docking with multiple backends.
Current backends:
- Boltz2 (affinity prediction)
- AutoDock Vina (traditional docking)
- Uni-Dock (GPU-accelerated docking)
- DiffDock (diffusion-based docking)

Adding new docking methods:
1. Create a new class that inherits from BaseDockingEngine
2. Implement the required methods: dock(), prepare_protein(), prepare_ligand()
3. Register the engine in DOCKING_ENGINES dictionary

=== AutoDock Vina Installation (Linux) ===

Option 1: Download pre-built binary
  wget https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64
  chmod +x vina_1.2.7_linux_x86_64
  sudo mv vina_1.2.7_linux_x86_64 /usr/local/bin/vina
  
Option 2: Build from source
  git clone https://github.com/ccsb-scripps/AutoDock-Vina.git
  cd AutoDock-Vina/build/linux/release
  make
  sudo cp vina /usr/local/bin/
  
Dependencies:
  pip install rdkit openbabel-wheel

Environment variable (optional):
  export VINA_PATH=/path/to/vina

Verify installation:
  vina --version
"""

import os
import logging
import tempfile
import subprocess
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class DockingStatus(Enum):
    """Status of a docking job."""
    PENDING = "pending"
    PREPARING = "preparing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class DockingPose:
    """Represents a single docking pose/conformation."""
    rank: int
    score: float  # Binding affinity or score (lower is better for most methods)
    rmsd: Optional[float] = None
    sdf_content: Optional[str] = None  # SDF format of the pose
    pdb_content: Optional[str] = None  # PDB format of the pose
    confidence: Optional[float] = None  # Confidence score (0-1)
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class DockingResult:
    """Result of a docking calculation."""
    status: DockingStatus
    ligand_smiles: str
    protein_id: Optional[str] = None
    engine: str = "unknown"
    poses: List[DockingPose] = None
    best_score: Optional[float] = None
    runtime_seconds: Optional[float] = None
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "status": self.status.value,
            "ligand_smiles": self.ligand_smiles,
            "protein_id": self.protein_id,
            "engine": self.engine,
            "poses": [
                {
                    "rank": p.rank,
                    "score": p.score,
                    "rmsd": p.rmsd,
                    "confidence": p.confidence,
                    "sdf": p.sdf_content,
                    "metadata": p.metadata
                }
                for p in (self.poses or [])
            ],
            "best_score": self.best_score,
            "runtime_seconds": self.runtime_seconds,
            "error": self.error_message
        }


class BaseDockingEngine(ABC):
    """
    Abstract base class for docking engines.
    
    To add a new docking method:
    1. Inherit from this class
    2. Implement all abstract methods
    3. Register in DOCKING_ENGINES
    """
    
    name: str = "base"
    description: str = "Base docking engine"
    supports_batch: bool = False
    requires_prepared_receptor: bool = True
    gpu_accelerated: bool = False
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if this docking engine is available/installed."""
        pass
    
    @abstractmethod
    def prepare_protein(
        self, 
        protein_input: Union[str, Path],
        output_path: Optional[Path] = None,
        **kwargs
    ) -> Path:
        """
        Prepare protein for docking.
        
        Args:
            protein_input: PDB ID, file path, or sequence
            output_path: Where to save prepared protein
            **kwargs: Engine-specific options
        
        Returns:
            Path to prepared protein file
        """
        pass
    
    @abstractmethod
    def prepare_ligand(
        self,
        smiles: str,
        output_path: Optional[Path] = None,
        **kwargs
    ) -> Path:
        """
        Prepare ligand for docking.
        
        Args:
            smiles: SMILES string of the ligand
            output_path: Where to save prepared ligand
            **kwargs: Engine-specific options
        
        Returns:
            Path to prepared ligand file
        """
        pass
    
    @abstractmethod
    def dock(
        self,
        protein: Union[str, Path],
        ligand: Union[str, Path],
        **kwargs
    ) -> DockingResult:
        """
        Perform docking calculation.
        
        Args:
            protein: Prepared protein file or ID
            ligand: SMILES or prepared ligand file
            **kwargs: Engine-specific options
        
        Returns:
            DockingResult with poses and scores
        """
        pass
    
    def dock_batch(
        self,
        protein: Union[str, Path],
        ligands: List[str],
        **kwargs
    ) -> List[DockingResult]:
        """
        Batch docking for multiple ligands.
        
        Default implementation calls dock() sequentially.
        Override for engines that support true batch processing.
        """
        results = []
        for ligand in ligands:
            try:
                result = self.dock(protein, ligand, **kwargs)
                results.append(result)
            except Exception as e:
                results.append(DockingResult(
                    status=DockingStatus.FAILED,
                    ligand_smiles=ligand,
                    engine=self.name,
                    error_message=str(e)
                ))
        return results


class Boltz2DockingEngine(BaseDockingEngine):
    """
    Boltz2-based affinity prediction.
    
    Uses structure prediction to estimate binding affinity.
    Not traditional docking but provides affinity estimates.
    """
    
    name = "boltz2"
    description = "Boltz2 structure-based affinity prediction"
    supports_batch = True
    requires_prepared_receptor = False
    gpu_accelerated = True
    
    def __init__(self):
        self._available = None
    
    def is_available(self) -> bool:
        if self._available is None:
            try:
                import boltz
                self._available = True
            except ImportError:
                self._available = False
        return self._available
    
    def prepare_protein(self, protein_input, output_path=None, **kwargs):
        """For Boltz2, just return the sequence or fetch from UniProt."""
        from ouroboros_agent.core.database_search import get_protein_sequence
        
        # If it's a UniProt ID, fetch sequence
        if isinstance(protein_input, str) and len(protein_input) < 20:
            result = get_protein_sequence(protein_input)
            if result.get("status") == "success":
                return result["sequence"]
        
        return protein_input
    
    def prepare_ligand(self, smiles, output_path=None, **kwargs):
        """For Boltz2, just return the SMILES."""
        return smiles
    
    def dock(self, protein, ligand, **kwargs):
        """Predict affinity using Boltz2."""
        try:
            from ouroboros_agent.core.affinity import predict_affinity
            
            result = predict_affinity(
                protein_sequence=protein if isinstance(protein, str) else str(protein),
                ligand_smiles=ligand if isinstance(ligand, str) else str(ligand),
                **kwargs
            )
            
            if result.get("status") == "success":
                return DockingResult(
                    status=DockingStatus.COMPLETED,
                    ligand_smiles=ligand,
                    engine=self.name,
                    poses=[DockingPose(
                        rank=1,
                        score=result.get("affinity_pred_value", 0),
                        confidence=result.get("affinity_probability_binary"),
                        metadata=result
                    )],
                    best_score=result.get("affinity_pred_value")
                )
            else:
                return DockingResult(
                    status=DockingStatus.FAILED,
                    ligand_smiles=ligand,
                    engine=self.name,
                    error_message=result.get("error", "Unknown error")
                )
        except Exception as e:
            return DockingResult(
                status=DockingStatus.FAILED,
                ligand_smiles=ligand,
                engine=self.name,
                error_message=str(e)
            )


class AutoDockVinaEngine(BaseDockingEngine):
    """
    AutoDock Vina docking engine.
    
    Traditional physics-based docking with good accuracy.
    
    Installation:
    1. Download Vina from: https://vina.scripps.edu/downloads/
    2. Extract and add to PATH, or set VINA_PATH environment variable
    3. For protein preparation, install MGLTools or use prepare_receptor4.py
    4. For ligand preparation, ensure Open Babel is installed: `pip install openbabel-wheel`
    
    Usage:
    ```python
    from ouroboros_agent.core.docking import dock_molecule
    
    result = dock_molecule(
        protein="path/to/protein.pdbqt",
        ligand="CCO",  # SMILES
        engine="vina",
        center=(10.0, 20.0, 30.0),  # Binding site center
        box_size=(20.0, 20.0, 20.0),  # Search box size
        exhaustiveness=8
    )
    ```
    """
    
    name = "vina"
    description = "AutoDock Vina molecular docking"
    supports_batch = False
    requires_prepared_receptor = True
    gpu_accelerated = False
    
    def __init__(self, vina_path: str = None):
        self.vina_path = vina_path or os.environ.get("VINA_PATH", "vina")
        self._available = None
        self._temp_dir = None
    
    def is_available(self) -> bool:
        if self._available is None:
            try:
                result = subprocess.run(
                    [self.vina_path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                self._available = result.returncode == 0
            except:
                # Try common locations
                common_paths = [
                    "vina",
                    "vina_1.2.5_windows_x86_64/vina.exe",
                    "/usr/local/bin/vina",
                    "/usr/bin/vina",
                    os.path.expanduser("~/vina/vina")
                ]
                for path in common_paths:
                    try:
                        result = subprocess.run(
                            [path, "--version"],
                            capture_output=True,
                            text=True,
                            timeout=10
                        )
                        if result.returncode == 0:
                            self.vina_path = path
                            self._available = True
                            break
                    except:
                        continue
                else:
                    self._available = False
        return self._available
    
    def _get_temp_dir(self) -> Path:
        """Get or create temporary directory for docking files."""
        if self._temp_dir is None:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="vina_"))
        return self._temp_dir
    
    def prepare_protein(self, protein_input, output_path=None, **kwargs) -> Path:
        """
        Prepare protein to PDBQT format.
        
        Args:
            protein_input: Path to PDB file or PDB ID
            output_path: Output PDBQT file path
            
        Returns:
            Path to PDBQT file
        """
        input_path = Path(protein_input)
        
        # If already PDBQT, return as is
        if input_path.suffix == ".pdbqt" and input_path.exists():
            return input_path
        
        # If it's a PDB ID, download it
        if not input_path.exists() and len(protein_input) == 4:
            import urllib.request
            temp_dir = self._get_temp_dir()
            pdb_file = temp_dir / f"{protein_input}.pdb"
            url = f"https://files.rcsb.org/download/{protein_input.upper()}.pdb"
            try:
                urllib.request.urlretrieve(url, pdb_file)
                input_path = pdb_file
            except Exception as e:
                raise ValueError(f"Failed to download PDB {protein_input}: {e}")
        
        if not input_path.exists():
            raise FileNotFoundError(f"Protein file not found: {protein_input}")
        
        # Convert PDB to PDBQT using Open Babel
        try:
            from openbabel import pybel
            
            mol = next(pybel.readfile("pdb", str(input_path)))
            
            # Remove waters and add charges
            output = output_path or self._get_temp_dir() / f"{input_path.stem}.pdbqt"
            mol.write("pdbqt", str(output), overwrite=True)
            
            return Path(output)
        except ImportError:
            raise ImportError(
                "Open Babel is required for protein preparation. "
                "Install with: pip install openbabel-wheel"
            )
    
    def prepare_ligand(self, smiles: str, output_path=None, **kwargs) -> Path:
        """
        Convert SMILES to PDBQT format.
        
        Args:
            smiles: SMILES string
            output_path: Output PDBQT file path
            
        Returns:
            Path to PDBQT file
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            from openbabel import pybel
            
            # Generate 3D coordinates with RDKit
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")
            
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            
            # Write to SDF
            temp_dir = self._get_temp_dir()
            sdf_file = temp_dir / f"ligand_{hash(smiles) % 10000}.sdf"
            writer = Chem.SDWriter(str(sdf_file))
            writer.write(mol)
            writer.close()
            
            # Convert to PDBQT using Open Babel
            ob_mol = next(pybel.readfile("sdf", str(sdf_file)))
            output = output_path or temp_dir / f"ligand_{hash(smiles) % 10000}.pdbqt"
            ob_mol.write("pdbqt", str(output), overwrite=True)
            
            return Path(output)
            
        except ImportError as e:
            raise ImportError(
                "RDKit and Open Babel are required for ligand preparation. "
                "Install with: pip install rdkit openbabel-wheel"
            )
    
    def dock(
        self, 
        protein: Union[str, Path], 
        ligand: Union[str, Path],
        center: tuple = None,
        box_size: tuple = None,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        energy_range: float = 3.0,
        **kwargs
    ) -> DockingResult:
        """
        Run Vina docking.
        
        Args:
            protein: Path to PDBQT file or PDB ID
            ligand: SMILES string or path to PDBQT file
            center: Binding site center (x, y, z)
            box_size: Search box size (x, y, z), default (20, 20, 20)
            exhaustiveness: Search exhaustiveness (default 8)
            num_modes: Number of binding modes to generate
            energy_range: Maximum energy difference between best and worst mode
            
        Returns:
            DockingResult with poses and scores
        """
        import time
        start_time = time.time()
        
        if not self.is_available():
            return DockingResult(
                status=DockingStatus.FAILED,
                ligand_smiles=str(ligand),
                engine=self.name,
                error_message="Vina not found. Please install AutoDock Vina and add to PATH."
            )
        
        try:
            # Prepare protein if needed
            if isinstance(protein, str) and not Path(protein).suffix == ".pdbqt":
                protein_pdbqt = self.prepare_protein(protein)
            else:
                protein_pdbqt = Path(protein)
            
            # Prepare ligand if SMILES
            if isinstance(ligand, str) and not Path(ligand).exists():
                ligand_smiles = ligand
                ligand_pdbqt = self.prepare_ligand(ligand)
            else:
                ligand_smiles = "unknown"
                ligand_pdbqt = Path(ligand)
            
            # Default box size
            if box_size is None:
                box_size = (20.0, 20.0, 20.0)
            
            # Auto-detect center if not provided
            if center is None:
                # Use geometric center of the protein
                center = self._get_protein_center(protein_pdbqt)
            
            # Output file
            temp_dir = self._get_temp_dir()
            output_pdbqt = temp_dir / "docked.pdbqt"
            
            # Run Vina
            cmd = [
                self.vina_path,
                "--receptor", str(protein_pdbqt),
                "--ligand", str(ligand_pdbqt),
                "--out", str(output_pdbqt),
                "--center_x", str(center[0]),
                "--center_y", str(center[1]),
                "--center_z", str(center[2]),
                "--size_x", str(box_size[0]),
                "--size_y", str(box_size[1]),
                "--size_z", str(box_size[2]),
                "--exhaustiveness", str(exhaustiveness),
                "--num_modes", str(num_modes),
                "--energy_range", str(energy_range)
            ]
            
            logger.info(f"Running Vina: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode != 0:
                return DockingResult(
                    status=DockingStatus.FAILED,
                    ligand_smiles=ligand_smiles,
                    engine=self.name,
                    error_message=f"Vina error: {result.stderr}"
                )
            
            # Parse output
            poses = self._parse_vina_output(output_pdbqt, result.stdout)
            
            runtime = time.time() - start_time
            
            return DockingResult(
                status=DockingStatus.COMPLETED,
                ligand_smiles=ligand_smiles,
                engine=self.name,
                poses=poses,
                best_score=poses[0].score if poses else None,
                runtime_seconds=runtime
            )
            
        except Exception as e:
            logger.exception(f"Vina docking error: {e}")
            return DockingResult(
                status=DockingStatus.FAILED,
                ligand_smiles=str(ligand),
                engine=self.name,
                error_message=str(e)
            )
    
    def _get_protein_center(self, pdbqt_file: Path) -> tuple:
        """Calculate geometric center of protein."""
        coords = []
        with open(pdbqt_file) as f:
            for line in f:
                if line.startswith("ATOM") or line.startswith("HETATM"):
                    try:
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        coords.append((x, y, z))
                    except:
                        pass
        
        if not coords:
            return (0.0, 0.0, 0.0)
        
        cx = sum(c[0] for c in coords) / len(coords)
        cy = sum(c[1] for c in coords) / len(coords)
        cz = sum(c[2] for c in coords) / len(coords)
        
        return (cx, cy, cz)
    
    def _parse_vina_output(self, output_pdbqt: Path, stdout: str) -> List[DockingPose]:
        """Parse Vina output to extract poses and scores."""
        poses = []
        
        # Parse scores from stdout
        scores = []
        for line in stdout.split('\n'):
            if line.strip().startswith('1') or line.strip().startswith('2'):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        mode = int(parts[0])
                        affinity = float(parts[1])
                        rmsd_lb = float(parts[2])
                        rmsd_ub = float(parts[3])
                        scores.append((mode, affinity, rmsd_lb, rmsd_ub))
                    except:
                        pass
        
        # Read PDBQT content for each model
        if output_pdbqt.exists():
            with open(output_pdbqt) as f:
                content = f.read()
            
            models = content.split("MODEL")
            for i, model in enumerate(models[1:], 1):  # Skip first empty
                pdb_content = "MODEL" + model.split("ENDMDL")[0] + "ENDMDL\n"
                
                # Find matching score
                score = 0.0
                rmsd = None
                for mode, affinity, rmsd_lb, rmsd_ub in scores:
                    if mode == i:
                        score = affinity
                        rmsd = rmsd_lb
                        break
                
                poses.append(DockingPose(
                    rank=i,
                    score=score,
                    rmsd=rmsd,
                    pdb_content=pdb_content
                ))
        
        return poses


class UniDockEngine(BaseDockingEngine):
    """
    Uni-Dock GPU-accelerated docking engine.
    
    Up to 1600x faster than AutoDock Vina on GPU.
    """
    
    name = "unidock"
    description = "Uni-Dock GPU-accelerated molecular docking"
    supports_batch = True
    requires_prepared_receptor = True
    gpu_accelerated = True
    
    def __init__(self, unidock_path: str = "unidock"):
        self.unidock_path = unidock_path
        self._available = None
    
    def is_available(self) -> bool:
        if self._available is None:
            try:
                result = subprocess.run(
                    [self.unidock_path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                self._available = result.returncode == 0
            except:
                self._available = False
        return self._available
    
    def prepare_protein(self, protein_input, output_path=None, **kwargs):
        raise NotImplementedError("Uni-Dock protein preparation not yet implemented")
    
    def prepare_ligand(self, smiles, output_path=None, **kwargs):
        raise NotImplementedError("Uni-Dock ligand preparation not yet implemented")
    
    def dock(self, protein, ligand, **kwargs):
        raise NotImplementedError("Uni-Dock docking not yet implemented")


class DiffDockEngine(BaseDockingEngine):
    """
    DiffDock - Diffusion-based molecular docking.
    
    State-of-the-art blind docking without requiring binding site.
    """
    
    name = "diffdock"
    description = "DiffDock diffusion-based molecular docking"
    supports_batch = True
    requires_prepared_receptor = False
    gpu_accelerated = True
    
    def __init__(self, diffdock_path: str = None):
        self.diffdock_path = diffdock_path or os.environ.get("DIFFDOCK_PATH")
        self._available = None
    
    def is_available(self) -> bool:
        if self._available is None:
            try:
                import torch
                # Check if DiffDock model is available
                model_path = Path(self.diffdock_path) / "models" if self.diffdock_path else None
                self._available = model_path and model_path.exists()
            except:
                self._available = False
        return self._available
    
    def prepare_protein(self, protein_input, output_path=None, **kwargs):
        """DiffDock can take raw PDB files."""
        return protein_input
    
    def prepare_ligand(self, smiles, output_path=None, **kwargs):
        """DiffDock takes SMILES directly."""
        return smiles
    
    def dock(self, protein, ligand, num_poses=10, **kwargs):
        raise NotImplementedError("DiffDock docking not yet implemented")


# =============================================================================
# Engine Registry
# =============================================================================

DOCKING_ENGINES: Dict[str, BaseDockingEngine] = {
    "boltz2": Boltz2DockingEngine(),
    "vina": AutoDockVinaEngine(),
    "unidock": UniDockEngine(),
    "diffdock": DiffDockEngine(),
}


def get_available_engines() -> List[Dict[str, Any]]:
    """Get list of available docking engines with their status."""
    return [
        {
            "name": engine.name,
            "description": engine.description,
            "available": engine.is_available(),
            "supports_batch": engine.supports_batch,
            "gpu_accelerated": engine.gpu_accelerated,
            "requires_prepared_receptor": engine.requires_prepared_receptor
        }
        for engine in DOCKING_ENGINES.values()
    ]


def get_engine(name: str) -> Optional[BaseDockingEngine]:
    """Get a docking engine by name."""
    return DOCKING_ENGINES.get(name.lower())


def dock_molecule(
    protein: str,
    ligand: str,
    engine: str = "boltz2",
    **kwargs
) -> DockingResult:
    """
    Dock a molecule using the specified engine.
    
    Args:
        protein: Protein sequence, PDB ID, or file path
        ligand: SMILES string
        engine: Docking engine name
        **kwargs: Engine-specific options
    
    Returns:
        DockingResult with poses and scores
    """
    docking_engine = get_engine(engine)
    if not docking_engine:
        raise ValueError(f"Unknown docking engine: {engine}")
    
    if not docking_engine.is_available():
        raise RuntimeError(f"Docking engine '{engine}' is not available")
    
    return docking_engine.dock(protein, ligand, **kwargs)


def dock_batch(
    protein: str,
    ligands: List[str],
    engine: str = "boltz2",
    **kwargs
) -> List[DockingResult]:
    """
    Batch dock multiple ligands.
    
    Args:
        protein: Protein sequence, PDB ID, or file path
        ligands: List of SMILES strings
        engine: Docking engine name
        **kwargs: Engine-specific options
    
    Returns:
        List of DockingResult objects
    """
    docking_engine = get_engine(engine)
    if not docking_engine:
        raise ValueError(f"Unknown docking engine: {engine}")
    
    if not docking_engine.is_available():
        raise RuntimeError(f"Docking engine '{engine}' is not available")
    
    return docking_engine.dock_batch(protein, ligands, **kwargs)
