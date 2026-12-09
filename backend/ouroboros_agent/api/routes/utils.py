"""
API routes for utility functions.
"""

from fastapi import APIRouter, HTTPException
from typing import Union, List, Optional
from pydantic import BaseModel, Field

from ouroboros_agent.api.schemas import (
    ValidateSmilesRequest,
    ValidateSmilesResponse,
    PartitionDatasetRequest,
    PartitionDatasetResponse,
    ErrorResponse
)
from ouroboros_agent.core.utils import (
    validate_smiles,
    batch_validate_smiles,
    partition_dataset,
    analyze_molecule
)

router = APIRouter(prefix="/utils", tags=["Utilities"])


# New schema for molecule analysis
class AnalyzeMoleculeRequest(BaseModel):
    """Request for comprehensive molecule analysis."""
    smiles: str = Field(..., description="SMILES string to analyze")
    include_image: bool = Field(default=True, description="Include base64 molecule image")


class MoleculeProperties(BaseModel):
    """Molecular properties."""
    molecular_weight: float
    exact_mass: float
    formula: str
    num_atoms: int
    num_heavy_atoms: int
    num_bonds: int
    logP: float
    TPSA: float
    num_h_donors: int
    num_h_acceptors: int
    num_rotatable_bonds: int
    lipinski_violations: int
    QED: Optional[float] = None
    SA_score: Optional[float] = None
    num_rings: int
    num_aromatic_rings: int
    num_aliphatic_rings: int
    fraction_csp3: float
    molar_refractivity: float
    num_heteroatoms: int
    num_stereocenters: int


class AnalyzeMoleculeResponse(BaseModel):
    """Response for molecule analysis."""
    valid: bool
    smiles: str
    canonical_smiles: Optional[str] = None
    properties: Optional[dict] = None
    image: Optional[str] = None
    lipinski_pass: Optional[bool] = None
    error: Optional[str] = None


@router.post(
    "/analyze",
    response_model=AnalyzeMoleculeResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Analyze Molecule",
    description="""
    Comprehensive molecular analysis with visualization and property calculation.
    
    Returns:
    - **Validity check**: Whether SMILES is valid
    - **Canonical SMILES**: Standardized SMILES representation
    - **Properties**: Full set of molecular descriptors including:
      - Basic: MW, formula, atom counts
      - Lipinski: LogP, TPSA, H-bond donors/acceptors, rotatable bonds
      - Drug-likeness: QED score
      - Synthetic Accessibility: SA score
      - Ring systems: aromatic/aliphatic ring counts
      - Stereocenters, fraction sp3, etc.
    - **Molecule Image**: Base64-encoded PNG image
    - **Lipinski Rule of Five**: Pass/fail status
    """
)
async def analyze_molecule_endpoint(request: AnalyzeMoleculeRequest):
    """Analyze a molecule comprehensively."""
    try:
        result = analyze_molecule(request.smiles, request.include_image)
        return AnalyzeMoleculeResponse(**result)
    except Exception as e:
        # Return a valid response with error info instead of 500
        return AnalyzeMoleculeResponse(
            valid=False,
            smiles=request.smiles,
            error=str(e)
        )


@router.post(
    "/validate-smiles",
    response_model=ValidateSmilesResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Validate SMILES",
    description="""
    Validate SMILES strings and get molecular information.
    
    Accepts either a single SMILES string or a list of SMILES.
    Returns validity status, canonical SMILES, molecular weight,
    and atom count.
    """
)
async def validate_smiles_endpoint(request: ValidateSmilesRequest):
    """Validate SMILES string(s)."""
    try:
        if isinstance(request.smiles, str):
            # Single SMILES
            result = validate_smiles(request.smiles)
            return ValidateSmilesResponse(
                status="success",
                valid=result["valid"],
                canonical_smiles=result["canonical_smiles"],
                mol_weight=result["mol_weight"],
                num_atoms=result["num_atoms"],
                error=result["error"]
            )
        else:
            # Batch validation
            result = batch_validate_smiles(request.smiles)
            return ValidateSmilesResponse(
                status="success",
                valid_count=result["valid_count"],
                invalid_count=result["invalid_count"],
                results=result["valid"] + [{"smiles": r["smiles"], "error": r["error"], "valid": False} for r in result["invalid"]]
            )
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/partition-dataset",
    response_model=PartitionDatasetResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Partition Dataset",
    description="""
    Partition a molecular dataset into train/valid/test splits.
    
    Supports scaffold-based and fingerprint clustering-based splitting
    to ensure proper evaluation of molecular models.
    
    Methods:
    - **skeleton**: Split by molecular skeleton
    - **CombineFP**: Split by combined fingerprints
    - **MACCS**: Split by MACCS fingerprints
    - **ECFP4**: Split by ECFP4 fingerprints
    """
)
async def partition_dataset_endpoint(request: PartitionDatasetRequest):
    """Partition a dataset."""
    try:
        result = partition_dataset(
            dataset_path=request.dataset_path,
            output_prefix=request.output_prefix,
            smiles_column=request.smiles_column,
            label_column=request.label_column,
            test_ratio=request.test_ratio,
            valid_ratio=request.valid_ratio,
            method=request.method,
            output_dir=request.output_dir
        )
        
        return PartitionDatasetResponse(
            status="success",
            train_path=result["train_path"],
            valid_path=result["valid_path"],
            test_path=result["test_path"],
            train_size=result["train_size"],
            valid_size=result["valid_size"],
            test_size=result["test_size"],
            method=result["method"]
        )
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Feature Cache Management
# ============================================================================

class CacheStatsResponse(BaseModel):
    """Response for cache statistics."""
    cache_dir: str
    memory_cached: List[str]
    disk_cached: List[str]
    libraries: dict


class PrecomputeRequest(BaseModel):
    """Request to precompute features for a library."""
    library: str = Field(..., description="Library name: MolGlueDB, commercial, diversity_smiles, macrocycles_smiles")
    feature_types: List[str] = Field(default=["morgan", "ouroboros"], description="Feature types to compute")
    force: bool = Field(default=False, description="Force recompute even if cache exists")


class PrecomputeResponse(BaseModel):
    """Response for precompute operation."""
    status: str
    library: str
    results: dict


@router.get(
    "/cache/stats",
    response_model=CacheStatsResponse,
    summary="Get Feature Cache Statistics",
    description="Get information about cached molecular features for similarity search."
)
async def get_cache_stats():
    """Get cache statistics."""
    from ouroboros_agent.core.feature_cache import feature_cache
    stats = feature_cache.get_cache_stats()
    return CacheStatsResponse(**stats)


@router.post(
    "/cache/precompute",
    response_model=PrecomputeResponse,
    summary="Precompute Library Features",
    description="""
    Pre-compute molecular fingerprints and embeddings for a library.
    
    This significantly speeds up similarity searches by avoiding
    on-the-fly feature computation.
    
    **Libraries:**
    - MolGlueDB: Main screening library
    - commercial: Commercial compounds
    - diversity_smiles: Diverse molecule set
    - macrocycles_smiles: Macrocyclic compounds
    
    **Feature types:**
    - morgan: Morgan/ECFP fingerprints (fast)
    - ouroboros: Neural embeddings (slower, more accurate)
    """
)
async def precompute_library_features(request: PrecomputeRequest):
    """Precompute features for a library."""
    from ouroboros_agent.core.feature_cache import feature_cache
    from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
    
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.OTHER.value,
        details={
            "name": f"Precompute Features: {request.library}",
            "description": f"Computing {request.feature_types} for {request.library}",
            "library": request.library,
            "feature_types": request.feature_types
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    try:
        results = feature_cache.precompute_library(
            library=request.library,
            feature_types=request.feature_types,
            force=request.force
        )
        
        job_manager.complete_job(job.id, result=results, summary=f"Precomputed {request.library} features")
        
        return PrecomputeResponse(
            status="success",
            library=request.library,
            results=results
        )
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/cache/precompute-all",
    summary="Precompute All Library Features",
    description="Pre-compute features for all available libraries."
)
async def precompute_all_libraries(force: bool = False):
    """Precompute features for all libraries."""
    from ouroboros_agent.core.feature_cache import feature_cache
    from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
    
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.OTHER.value,
        details={
            "name": "Precompute All Library Features",
            "description": "Computing features for all libraries"
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    try:
        results = feature_cache.precompute_all_libraries(force=force)
        job_manager.complete_job(job.id, result=results, summary="All library features computed")
        return {"status": "success", "results": results}
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        raise HTTPException(status_code=500, detail=str(e))

