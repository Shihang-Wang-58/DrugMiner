"""
API routes for virtual screening.
"""

import logging
import asyncio
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from typing import Optional, List, Union

logger = logging.getLogger(__name__)

# Thread pool for running sync tasks without blocking the event loop
_thread_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ScreeningWorker")

# Beijing timezone (UTC+8) and default expiry
BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_EXPIRY_HOURS = 48

def get_expiry_timestamp() -> str:
    """Get the expiry timestamp (48 hours from now in Beijing time)."""
    now = datetime.now(BEIJING_TZ)
    expires = now + timedelta(hours=DEFAULT_EXPIRY_HOURS)
    return expires.isoformat()

from ouroboros_agent.api.schemas import (
    ScreeningRequest,
    ScreeningResponse,
    SimilarityRequest,
    SimilarityResponse,
    BatchSimilarityRequest,
    BatchSimilarityResponse,
    SimilarityMatrixRequest,
    SimilarityMatrixResponse,
    DiversityRequest,
    DiversityResponse,
    ErrorResponse
)
from ouroboros_agent.core.screening import (
    pharm_profiler_screening,
    calculate_similarity,
    calculate_similarity_ouroboros,
    batch_similarity,
    similarity_matrix,
    diversity_analysis
)
from ouroboros_agent.config import get_config
from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
from ouroboros_agent.core.auth import get_current_user
from ouroboros_agent.core.result_storage import result_storage

router = APIRouter(prefix="/screening", tags=["Virtual Screening"])


@router.post(
    "/pharm-profiler",
    response_model=ScreeningResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Perform PharmProfiler Virtual Screening",
    description="""
    Perform ligand-based virtual screening using Ouroboros encoding.
    
    This endpoint searches for molecules with specific pharmacological profiles
    in compound libraries. It can be used for:
    - Virtual screening of commercial compound libraries
    - Target identification through ligand similarity
    """
)
async def run_pharm_profiler(request: ScreeningRequest):
    """Run PharmProfiler virtual screening."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.PHARM_PROFILER.value,
        details={
            "name": f"PharmProfiler: {request.job_name or 'Screening'}",
            "description": f"Virtual screening with PharmProfiler",
            "job_name": request.job_name
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    try:
        config = get_config()
        model_path = config.get_model_path(request.model_name)
        
        result = pharm_profiler_screening(
            model_path=str(model_path),
            compound_library_path=request.compound_library_path,
            profile_path=request.profile_path,
            job_name=request.job_name,
            smiles_column=request.smiles_column,
            label_column=request.label_column,
            probe_cluster=request.probe_cluster,
            flooding=request.flooding,
            keep_top=request.keep_top
        )
        
        # Build response
        response = ScreeningResponse(
            status="success",
            results_path=result["results_path"],
            num_compounds=result["num_compounds"],
            num_results=result["num_results"],
            top_scores=result["top_scores"]
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job.id, 
            result=response.model_dump(), 
            summary=f"Found {result['num_results']} hits"
        )
        
        return response
        
    except FileNotFoundError as e:
        job_manager.fail_job(job.id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/similarity",
    response_model=SimilarityResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Calculate Molecular Similarity",
    description="""
    Calculate the similarity between two molecules.
    
    **Fingerprint-based (fast, default):**
    - morgan: Morgan/ECFP fingerprints
    - rdkit: RDKit topological fingerprints
    - maccs: MACCS keys
    - topological: Topological torsion fingerprints
    
    **Ouroboros-based (set use_ouroboros=true):**
    Uses deep learning embeddings for pharmacological similarity.
    Metrics: Cosine, Pearson, Euclidean, Manhattan
    """
)
async def compute_similarity(request: SimilarityRequest):
    """Calculate molecular similarity."""
    try:
        if request.use_ouroboros:
            config = get_config()
            model_path = config.get_model_path(request.model_name)
            
            result = calculate_similarity_ouroboros(
                smiles1=request.smiles1,
                smiles2=request.smiles2,
                model_path=str(model_path),
                metric=request.metric
            )
            
            return SimilarityResponse(
                status="success",
                smiles1=result["smiles1"],
                smiles2=result["smiles2"],
                similarity=result["similarity"],
                metric=result["metric"],
                fingerprint="ouroboros_embedding"
            )
        else:
            result = calculate_similarity(
                smiles1=request.smiles1,
                smiles2=request.smiles2,
                fingerprint=request.fingerprint
            )
            
            if result.get("error"):
                raise HTTPException(status_code=400, detail=result["error"])
            
            return SimilarityResponse(
                status="success",
                smiles1=result["smiles1"],
                smiles2=result["smiles2"],
                similarity=result["similarity"],
                metric=result["metric"],
                fingerprint=result["fingerprint"]
            )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/batch-similarity",
    response_model=BatchSimilarityResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Batch Similarity Calculation",
    description="""
    Calculate similarity of one query molecule against multiple targets.
    Returns the top K most similar molecules.
    """
)
async def compute_batch_similarity(request: BatchSimilarityRequest):
    """Calculate batch similarity."""
    try:
        result = batch_similarity(
            query_smiles=request.query_smiles,
            target_smiles_list=request.target_smiles_list,
            fingerprint=request.fingerprint,
            top_k=request.top_k
        )
        
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])
        
        return BatchSimilarityResponse(
            status="success",
            query_smiles=result["query_smiles"],
            total_targets=result["total_targets"],
            valid_targets=result["valid_targets"],
            invalid_targets=result["invalid_targets"],
            top_matches=result["top_matches"],
            fingerprint=result["fingerprint"],
            metric=result["metric"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/similarity-matrix",
    response_model=SimilarityMatrixResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Pairwise Similarity Matrix",
    description="""
    Calculate pairwise similarity matrix for a list of molecules.
    Returns the full matrix and summary statistics.
    """
)
async def compute_similarity_matrix(request: SimilarityMatrixRequest):
    """Calculate pairwise similarity matrix."""
    try:
        result = similarity_matrix(
            smiles_list=request.smiles_list,
            fingerprint=request.fingerprint
        )
        
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])
        
        return SimilarityMatrixResponse(
            status="success",
            smiles=result["smiles"],
            num_molecules=result["num_molecules"],
            invalid_count=result["invalid_count"],
            matrix=result["matrix"],
            statistics=result["statistics"],
            fingerprint=result["fingerprint"],
            metric=result["metric"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/diversity",
    response_model=DiversityResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Chemical Diversity Analysis",
    description="""
    Analyze the chemical diversity of a molecule set.
    
    Returns:
    - Number of clusters (Butina clustering)
    - Diversity score (average pairwise distance)
    - Cluster assignments
    """
)
async def compute_diversity(request: DiversityRequest):
    """Analyze chemical diversity."""
    try:
        result = diversity_analysis(
            smiles_list=request.smiles_list,
            fingerprint=request.fingerprint,
            cluster_threshold=request.cluster_threshold
        )
        
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])
        
        return DiversityResponse(
            status="success",
            num_molecules=result["num_molecules"],
            invalid_count=result["invalid_count"],
            num_clusters=result["num_clusters"],
            largest_cluster=result["largest_cluster"],
            singletons=result["singletons"],
            avg_cluster_size=result["avg_cluster_size"],
            diversity_score=result["diversity_score"],
            cluster_threshold=result["cluster_threshold"],
            cluster_assignments=result["cluster_assignments"],
            fingerprint=result["fingerprint"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Simple Library Search (for frontend)
# ============================================================================

from pydantic import BaseModel, Field
from typing import List, Optional


class SimpleSearchRequest(BaseModel):
    """Simple similarity search request."""
    smiles: str = Field(..., description="Query SMILES")
    library: str = Field(default="commercial", description="Library to search: commercial, diversity, macrocycles")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results")
    fingerprint: str = Field(default="morgan", description="Fingerprint type")


class SearchResult(BaseModel):
    """Single search result."""
    smiles: str
    similarity: float
    rank: int


class SimpleSearchResponse(BaseModel):
    """Simple search response."""
    status: str
    query_smiles: str
    library: str
    num_results: int
    results: List[SearchResult]
    job_id: Optional[str] = None
    error: Optional[str] = None


class OuroborosSimilarityUploadRequest(BaseModel):
    """Ouroboros embedding similarity request for direct pair or uploaded targets."""
    query_smiles: str = Field(..., description="Query SMILES")
    target_smiles: Optional[str] = Field(None, description="Single target SMILES")
    target_smiles_list: List[str] = Field(default_factory=list, description="Target SMILES list parsed from upload")
    top_k: int = Field(default=100, ge=1, le=2000, description="Number of ranked results to return")
    model_name: str = Field(default="Ouroboros_M1c", description="Ouroboros model name")


class OuroborosSimilarityUploadResponse(BaseModel):
    """Ouroboros embedding similarity response."""
    status: str
    job_id: Optional[str] = None
    query_smiles: str
    total_targets: int = 0
    valid_targets: int = 0
    invalid_targets: int = 0
    results: List[SearchResult] = Field(default_factory=list)
    metric: str = "cosine"
    model_name: str = "Ouroboros_M1c"
    download_url: Optional[str] = None
    expires_at: Optional[str] = None
    error: Optional[str] = None


@router.post(
    "/ouroboros-similarity",
    response_model=OuroborosSimilarityUploadResponse,
    summary="Ouroboros Embedding Similarity",
    description="Compare one query SMILES against one target SMILES or an uploaded target list using Ouroboros_M1c embeddings."
)
async def ouroboros_similarity_upload(
    request: OuroborosSimilarityUploadRequest,
    user: dict = Depends(get_current_user)
):
    targets = []
    if request.target_smiles:
        targets.append(request.target_smiles)
    targets.extend(request.target_smiles_list or [])
    targets = [s.strip() for s in targets if isinstance(s, str) and s.strip()]
    if not targets:
        raise HTTPException(status_code=400, detail="At least one target SMILES is required")
    if len(targets) > 5000:
        raise HTTPException(status_code=400, detail="At most 5000 target SMILES are supported per request")

    job = job_manager.create_job(
        job_type=JobType.SIMILARITY_SEARCH.value,
        user_id=user["id"],
        details={
            "name": "Ouroboros Similarity",
            "description": f"Ouroboros embedding similarity for {len(targets)} target molecules",
            "query_smiles": request.query_smiles[:80],
            "num_targets": len(targets),
            "model_name": request.model_name,
            "method": "ouroboros_embedding",
        },
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)

    def _run_sync():
        try:
            import pandas as pd
            config = get_config()
            model_path = config.get_model_path(request.model_name)
            job_manager.update_job(job.id, progress=20.0)
            result = batch_similarity(
                query_smiles=request.query_smiles,
                target_smiles_list=targets,
                fingerprint="ouroboros",
                top_k=min(request.top_k, len(targets)),
                model_path=str(model_path),
            )
            if result.get("error"):
                raise ValueError(result["error"])
            job_manager.update_job(job.id, progress=85.0)

            ranked_results = [
                SearchResult(
                    smiles=item["smiles"],
                    similarity=float(item["similarity"]),
                    rank=index + 1,
                )
                for index, item in enumerate(result.get("results", []))
            ]

            csv_content = pd.DataFrame([
                {"rank": r.rank, "query_smiles": result.get("query_smiles"), "target_smiles": r.smiles, "similarity": r.similarity}
                for r in ranked_results
            ]).to_csv(index=False)
            stored_result = result_storage.store_result(
                job_id=job.id,
                content=csv_content,
                filename=f"ouroboros_similarity_{job.id}.csv",
                content_type="text/csv",
                user_id=user["id"],
            )

            response = OuroborosSimilarityUploadResponse(
                status="success",
                job_id=job.id,
                query_smiles=result.get("query_smiles", request.query_smiles),
                total_targets=int(result.get("total_targets", len(targets))),
                valid_targets=int(result.get("valid_targets", len(ranked_results))),
                invalid_targets=int(result.get("invalid_targets", 0)),
                results=ranked_results,
                metric=result.get("metric", "cosine"),
                model_name=request.model_name,
                download_url=result_storage.get_download_url(stored_result.id),
                expires_at=stored_result.expires_at,
            )
            job_manager.complete_job(
                job.id,
                result=response.model_dump() if hasattr(response, "model_dump") else response.dict(),
                summary=f"Computed Ouroboros similarity for {response.valid_targets} valid targets",
            )
            return response
        except Exception as e:
            import traceback
            logger.exception("Ouroboros similarity failed")
            job_manager.fail_job(job.id, str(e))
            return OuroborosSimilarityUploadResponse(
                status="error",
                job_id=job.id,
                query_smiles=request.query_smiles,
                total_targets=len(targets),
                model_name=request.model_name,
                error=f"{str(e)}\n{traceback.format_exc()}",
            )

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, _run_sync)


@router.post(
    "/search",
    response_model=SimpleSearchResponse,
    summary="Simple Library Search",
    description="""
    Search for similar molecules in a compound library.
    
    Available libraries:
    - **commercial**: Commercial compound library
    - **diversity**: Diverse molecule set
    - **macrocycles**: Macrocyclic compounds
    """
)
async def simple_library_search(request: SimpleSearchRequest):
    """Search for similar molecules in a library."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.SIMILARITY_SEARCH.value,
        details={
            "name": f"Library Search: {request.library}",
            "description": f"Searching {request.library} library with {request.fingerprint} fingerprint",
            "library": request.library,
            "fingerprint": request.fingerprint
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    try:
        import pandas as pd
        from pathlib import Path
        
        config = get_config()
        
        # Map library name to file
        library_files = {
            "commercial": config.datasets_dir / "commercial.csv",
            "diversity": config.datasets_dir / "Generator" / "diversity_smiles.csv",
            "macrocycles": config.datasets_dir / "Generator" / "macrocycles_smiles.csv",
        }
        
        if request.library not in library_files:
            return SimpleSearchResponse(
                status="error",
                query_smiles=request.smiles,
                library=request.library,
                num_results=0,
                results=[],
                error=f"Unknown library: {request.library}. Available: {list(library_files.keys())}"
            )
        
        library_path = library_files[request.library]
        
        if not library_path.exists():
            return SimpleSearchResponse(
                status="error",
                query_smiles=request.smiles,
                library=request.library,
                num_results=0,
                results=[],
                error=f"Library file not found: {library_path}"
            )
        
        # Load library
        df = pd.read_csv(library_path)
        
        # Find SMILES column
        smiles_col = None
        for col in ['SMILES', 'smiles', 'Smiles', 'canonical_smiles']:
            if col in df.columns:
                smiles_col = col
                break
        
        if smiles_col is None:
            smiles_col = df.columns[0]  # Assume first column
        
        target_smiles = df[smiles_col].dropna().tolist()[:1000]  # Limit for performance
        
        # Calculate similarities
        result = batch_similarity(
            query_smiles=request.smiles,
            target_smiles_list=target_smiles,
            fingerprint=request.fingerprint,
            top_k=request.top_k
        )
        
        if result.get("error"):
            return SimpleSearchResponse(
                status="error",
                query_smiles=request.smiles,
                library=request.library,
                num_results=0,
                results=[],
                error=result["error"]
            )
        
        # Format results
        search_results = [
            SearchResult(
                smiles=item["smiles"],
                similarity=item["similarity"],
                rank=i + 1
            )
            for i, item in enumerate(result["results"])
        ]
        
        # Build response
        response = SimpleSearchResponse(
            status="success",
            query_smiles=request.smiles,
            library=request.library,
            num_results=len(search_results),
            results=search_results,
            job_id=job.id
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job.id, 
            result=response.model_dump(), 
            summary=f"Found {len(search_results)} similar molecules"
        )
        
        return response
        
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        return SimpleSearchResponse(
            status="error",
            query_smiles=request.smiles,
            library=request.library,
            num_results=0,
            results=[],
            error=str(e)
        )


# ============================================================================
# Built-in Library Search (for demo/frontend, no external files needed)
# ============================================================================

class BuiltinLibrarySearchRequest(BaseModel):
    """Built-in library search request for demo purposes."""
    smiles: str = Field(..., description="Query SMILES string")
    fingerprint_type: str = Field(default="morgan", description="Fingerprint type: morgan, rdkit, maccs, topological")
    top_k: int = Field(default=5, ge=1, le=10, description="Number of similar molecules to return")


class BuiltinSearchResult(BaseModel):
    """Single search result with molecule name."""
    name: str
    smiles: str
    similarity: float
    rank: int


class BuiltinLibrarySearchResponse(BaseModel):
    """Built-in library search response."""
    status: str
    query_smiles: str
    fingerprint_type: str
    num_results: int
    results: List[BuiltinSearchResult]
    error: Optional[str] = None


# Built-in demo library of common drugs
DEMO_LIBRARY = [
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
    {"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1"},
    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(c(=O)n2C)C"},
    {"name": "Nicotine", "smiles": "CN1CCC[C@H]1c2cccnc2"},
    {"name": "Penicillin G", "smiles": "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"},
    {"name": "Morphine", "smiles": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5"},
    {"name": "Diazepam", "smiles": "CN1C(=O)CN=C(c2ccccc2)c3cc(Cl)ccc13"},
    {"name": "Warfarin", "smiles": "CC(=O)CC(c1ccccc1)c2c(O)c3ccccc3oc2=O"},
    {"name": "Metformin", "smiles": "CN(C)C(=N)NC(=N)N"},
]


@router.post(
    "/library-search",
    response_model=BuiltinLibrarySearchResponse,
    summary="Built-in Library Search",
    description="""
    Search for similar molecules in a built-in demo library.
    
    This endpoint uses a built-in library of common drug molecules for demonstration purposes.
    No external files are required.
    
    **Available molecules**: Aspirin, Ibuprofen, Acetaminophen, Caffeine, Nicotine, Penicillin G, Morphine, Diazepam, Warfarin, Metformin
    
    **Fingerprint types**: morgan (ECFP4), rdkit, maccs, topological
    """
)
async def builtin_library_search(request: BuiltinLibrarySearchRequest):
    """Search for similar molecules in the built-in demo library."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, MACCSkeys, RDKFingerprint
        from rdkit import DataStructs
        
        # Parse query molecule
        query_mol = Chem.MolFromSmiles(request.smiles)
        if query_mol is None:
            return BuiltinLibrarySearchResponse(
                status="error",
                query_smiles=request.smiles,
                fingerprint_type=request.fingerprint_type,
                num_results=0,
                results=[],
                error="Invalid SMILES string"
            )
        
        # Generate query fingerprint
        fp_type = request.fingerprint_type.lower()
        if fp_type == "morgan":
            query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
        elif fp_type == "rdkit":
            query_fp = RDKFingerprint(query_mol)
        elif fp_type == "maccs":
            query_fp = MACCSkeys.GenMACCSKeys(query_mol)
        elif fp_type == "topological":
            query_fp = RDKFingerprint(query_mol)
        else:
            query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
        
        # Calculate similarities with all library molecules
        similarities = []
        for mol_info in DEMO_LIBRARY:
            lib_mol = Chem.MolFromSmiles(mol_info["smiles"])
            if lib_mol is None:
                continue
            
            # Generate library molecule fingerprint
            if fp_type == "morgan":
                lib_fp = AllChem.GetMorganFingerprintAsBitVect(lib_mol, 2, nBits=2048)
            elif fp_type == "rdkit":
                lib_fp = RDKFingerprint(lib_mol)
            elif fp_type == "maccs":
                lib_fp = MACCSkeys.GenMACCSKeys(lib_mol)
            elif fp_type == "topological":
                lib_fp = RDKFingerprint(lib_mol)
            else:
                lib_fp = AllChem.GetMorganFingerprintAsBitVect(lib_mol, 2, nBits=2048)
            
            # Calculate Tanimoto similarity
            similarity = DataStructs.TanimotoSimilarity(query_fp, lib_fp)
            similarities.append({
                "name": mol_info["name"],
                "smiles": mol_info["smiles"],
                "similarity": similarity
            })
        
        # Sort by similarity (descending) and take top_k
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        top_results = similarities[:request.top_k]
        
        # Format results
        search_results = [
            BuiltinSearchResult(
                name=item["name"],
                smiles=item["smiles"],
                similarity=item["similarity"],
                rank=i + 1
            )
            for i, item in enumerate(top_results)
        ]
        
        return BuiltinLibrarySearchResponse(
            status="success",
            query_smiles=request.smiles,
            fingerprint_type=request.fingerprint_type,
            num_results=len(search_results),
            results=search_results
        )
        
    except Exception as e:
        return BuiltinLibrarySearchResponse(
            status="error",
            query_smiles=request.smiles,
            fingerprint_type=request.fingerprint_type,
            num_results=0,
            results=[],
            error=str(e)
        )


# ============================================================================
# Library-Based Search Endpoints (Using compound_library)
# ============================================================================

import warnings
# Suppress RDKit deprecation warnings
warnings.filterwarnings("ignore", message=".*DEPRECATION WARNING.*MorganGenerator.*")


class LibrarySearchRequest(BaseModel):
    """Library search request with library selection."""
    smiles: str = Field(..., description="Query SMILES string")
    library: str = Field(default="MolGlueDB", description="Library name: MolGlueDB, diversity_smiles, macrocycles_smiles")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results")
    fingerprint_type: str = Field(default="morgan", description="Fingerprint: morgan, rdkit, maccs")


class LibrarySearchResult(BaseModel):
    """Search result from library."""
    smiles: str
    name: Optional[str] = None
    similarity: float
    rank: int


class LibrarySearchResponse(BaseModel):
    """Library search response."""
    status: str
    query_smiles: str
    library: str
    method: str
    num_results: int
    results: List[LibrarySearchResult]
    job_id: Optional[str] = None
    expires_at: Optional[str] = None
    error: Optional[str] = None


def get_available_libraries():
    """Get list of available compound libraries."""
    config = get_config()
    library_dir = config.datasets_dir / "compound_library"
    if not library_dir.exists():
        return []
    return [f.stem for f in library_dir.glob("*.csv")]


@router.get("/libraries")
async def list_libraries():
    """List available compound libraries."""
    libraries = get_available_libraries()
    return {"libraries": libraries}


@router.post(
    "/fingerprint-search",
    response_model=LibrarySearchResponse,
    summary="Fingerprint-based Library Search",
    description="""
    Search for similar molecules in a compound library using molecular fingerprints.
    
    **Libraries**: Available in datasets/compound_library/ folder
    **Fingerprints**: morgan (ECFP4), rdkit, maccs
    """
)
async def fingerprint_library_search(
    request: LibrarySearchRequest,
    user: dict = Depends(get_current_user)
):
    """Search using molecular fingerprints."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.SIMILARITY_SEARCH.value,
        details={
            "name": f"Fingerprint Search: {request.library}",
            "description": f"Searching {request.library} for similar molecules",
            "query_smiles": request.smiles[:50],
            "library": request.library,
            "method": "fingerprint",
            "fingerprint_type": request.fingerprint_type
        },
        user_id=user["id"]
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    # Run the actual search in a thread pool to not block the event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        _thread_pool,
        _fingerprint_search_sync,
        request.smiles,
        request.library,
        request.fingerprint_type,
        request.top_k,
        job.id
    )
    
    # Add job_id to result
    result.job_id = job.id
    
    return result


def _fingerprint_search_sync(query_smiles: str, library: str, fingerprint_type: str, top_k: int, job_id: str) -> LibrarySearchResponse:
    """Synchronous fingerprint search - runs in thread pool. Uses feature cache for speed."""
    try:
        logger.info(f"🔍 Starting fingerprint search with cache...")
        import numpy as np
        from rdkit import Chem
        from rdkit.Chem import AllChem, MACCSkeys, RDKFingerprint
        from ouroboros_agent.core.feature_cache import feature_cache
        
        config = get_config()
        
        # Parse query molecule
        query_mol = Chem.MolFromSmiles(query_smiles)
        if query_mol is None:
            job_manager.fail_job(job_id, "Invalid SMILES string")
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="fingerprint",
                num_results=0,
                results=[],
                error="Invalid SMILES string"
            )
        
        query_canonical = Chem.MolToSmiles(query_mol)
        
        # Map fingerprint type to cache format
        fp_type = fingerprint_type.lower()
        cache_fp_type = "morgan" if fp_type in ["morgan", "ecfp4"] else fp_type
        
        # Try to use cached features first
        cache_data = feature_cache.get_cache(library, cache_fp_type)
        
        if cache_data is not None:
            logger.info(f"📦 Using cached fingerprints for {library}_{cache_fp_type} ({len(cache_data['smiles_list'])} molecules)")
            
            # Generate query fingerprint as numpy array
            if cache_fp_type == "morgan":
                query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
                query_arr = np.zeros(2048)
                for i in query_fp.GetOnBits():
                    query_arr[i] = 1
            else:
                # For other types, recompute normally
                cache_data = None
        
        if cache_data is not None:
            # Fast vectorized similarity calculation
            lib_features = cache_data['features']
            lib_smiles = cache_data['smiles_list']
            
            # Tanimoto similarity: intersection / union
            # For bit vectors: (A & B).sum() / (A | B).sum()
            # Simplified for 0/1 arrays: dot product / (sum_a + sum_b - dot)
            intersection = np.dot(lib_features, query_arr)
            sum_query = query_arr.sum()
            sum_lib = lib_features.sum(axis=1)
            union = sum_query + sum_lib - intersection
            similarities = np.where(union > 0, intersection / union, 0)
            
            # Get top_k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for rank, idx in enumerate(top_indices):
                results.append(LibrarySearchResult(
                    smiles=lib_smiles[idx],
                    name=None,
                    similarity=float(similarities[idx]),
                    rank=rank + 1
                ))
            
            # Build response
            response = LibrarySearchResponse(
                status="success",
                query_smiles=query_smiles,
                library=library,
                method="fingerprint",
                num_results=len(results),
                results=results,
                job_id=job_id,
                expires_at=get_expiry_timestamp()
            )
            
            # Complete job with full results for history retrieval
            job_manager.complete_job(
                job_id, 
                result=response.model_dump(), 
                summary=f"Found {len(results)} similar molecules (cached)"
            )
            
            return response
        
        # Fallback to non-cached search
        logger.info(f"📊 Cache not found, computing fingerprints on the fly...")
        import pandas as pd
        from rdkit import DataStructs
        
        library_path = config.datasets_dir / "compound_library" / f"{library}.csv"
        
        # Also check Generator folder
        if not library_path.exists():
            library_path = config.datasets_dir / "Generator" / f"{library}.csv"
        
        if not library_path.exists():
            job_manager.fail_job(job_id, f"Library not found: {library}")
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="fingerprint",
                num_results=0,
                results=[],
                error=f"Library not found: {library}. Available: {get_available_libraries()}"
            )
        
        # Generate query fingerprint
        if fp_type == "morgan" or fp_type == "ecfp4":
            query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
        elif fp_type == "rdkit":
            query_fp = RDKFingerprint(query_mol)
        elif fp_type == "maccs":
            query_fp = MACCSkeys.GenMACCSKeys(query_mol)
        else:
            query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
        
        # Load library with encoding fallback
        encodings_to_try = ['utf-8', 'latin-1', 'gbk', 'cp1252', 'iso-8859-1']
        df = None
        for encoding in encodings_to_try:
            try:
                df = pd.read_csv(library_path, encoding=encoding)
                logger.info(f"📊 Loaded library with {len(df)} rows using {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        if df is None:
            job_manager.fail_job(job_id, "Failed to read library file")
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="fingerprint",
                num_results=0,
                results=[],
                error=f"Failed to read library file with any supported encoding"
            )
        
        # Find SMILES column
        smiles_col = None
        for col in ['SMILES', 'smiles', 'Smiles', 'canonical_smiles']:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col is None:
            smiles_col = df.columns[0]
        
        # Find name column - check multiple common column names
        name_col = None
        for col in ['Name', 'name', 'NAME', 'Title', 'title', 'TITLE', 
                    'Compound', 'compound', 'COMPOUND', 'CompoundName', 'compound_name',
                    'Molecule', 'molecule', 'MOLECULE', 'MoleculeName', 'molecule_name',
                    'ID', 'id', 'DATAID', 'CAS', 'cas', 'ChEMBL', 'chembl']:
            if col in df.columns:
                name_col = col
                break
        
        # Calculate similarities
        similarities = []
        for idx, row in df.iterrows():
            lib_smiles = row[smiles_col]
            if pd.isna(lib_smiles):
                continue
            
            lib_mol = Chem.MolFromSmiles(str(lib_smiles))
            if lib_mol is None:
                continue
            
            try:
                if fp_type == "morgan" or fp_type == "ecfp4":
                    lib_fp = AllChem.GetMorganFingerprintAsBitVect(lib_mol, 2, nBits=2048)
                elif fp_type == "rdkit":
                    lib_fp = RDKFingerprint(lib_mol)
                elif fp_type == "maccs":
                    lib_fp = MACCSkeys.GenMACCSKeys(lib_mol)
                else:
                    lib_fp = AllChem.GetMorganFingerprintAsBitVect(lib_mol, 2, nBits=2048)
                
                similarity = DataStructs.TanimotoSimilarity(query_fp, lib_fp)
                
                name = None
                if name_col and not pd.isna(row.get(name_col)):
                    name = str(row[name_col])
                
                similarities.append({
                    "smiles": str(lib_smiles),
                    "name": name,
                    "similarity": similarity
                })
            except Exception as e:
                continue
        
        logger.info(f"✅ Found {len(similarities)} valid molecules from {len(df)} total")
        
        # Sort and take top_k
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        top_results = similarities[:top_k]
        
        results = [
            LibrarySearchResult(
                smiles=item["smiles"],
                name=item.get("name"),
                similarity=item["similarity"],
                rank=i + 1
            )
            for i, item in enumerate(top_results)
        ]
        
        # Build response
        response = LibrarySearchResponse(
            status="success",
            query_smiles=query_smiles,
            library=library,
            method="fingerprint",
            num_results=len(results),
            results=results,
            job_id=job_id,
            expires_at=get_expiry_timestamp()
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job_id, 
            result=response.model_dump(), 
            summary=f"Found {len(results)} similar molecules"
        )
        
        return response
        
    except Exception as e:
        import traceback
        logger.error(f"❌ Fingerprint search error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        job_manager.fail_job(job_id, str(e))
        return LibrarySearchResponse(
            status="error",
            query_smiles=query_smiles,
            library=library,
            method="fingerprint",
            num_results=0,
            results=[],
            error=str(e)
        )


class OuroborosSearchRequest(BaseModel):
    """Ouroboros-based similarity search."""
    smiles: str = Field(..., description="Query SMILES string")
    library: str = Field(default="MolGlueDB", description="Library name")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results")
    model_name: str = Field(default="Ouroboros_M1c", description="Ouroboros model")


@router.post(
    "/ouroboros-search",
    response_model=LibrarySearchResponse,
    summary="Ouroboros-based Library Search",
    description="""
    Search for similar molecules using Ouroboros neural embeddings.
    
    This uses the Ouroboros model to compute molecular embeddings and 
    find similar molecules based on cosine similarity in embedding space.
    """
)
async def ouroboros_library_search(
    request: OuroborosSearchRequest,
    user: dict = Depends(get_current_user)
):
    """Search using Ouroboros embeddings."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.SIMILARITY_SEARCH.value,
        details={
            "name": f"Ouroboros Search: {request.library}",
            "description": f"Searching {request.library} using Ouroboros embeddings",
            "query_smiles": request.smiles[:50],
            "library": request.library,
            "method": "ouroboros"
        },
        user_id=user["id"]
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    # Run the actual search in a thread pool to not block the event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        _thread_pool,
        _ouroboros_search_sync,
        request.smiles,
        request.library,
        request.top_k,
        job.id
    )
    
    # Add job_id to result
    result.job_id = job.id
    
    return result


def _ouroboros_search_sync(query_smiles: str, library: str, top_k: int, job_id: str) -> LibrarySearchResponse:
    """Synchronous Ouroboros search - runs in thread pool. Uses feature cache for speed."""
    try:
        import os
        import numpy as np
        import pandas as pd
        from rdkit import Chem
        import torch
        from ouroboros_agent.core.feature_cache import feature_cache
        
        # Disable torch dynamo to avoid FX tracing compatibility issues
        os.environ['TORCH_COMPILE_DISABLE'] = '1'
        os.environ['TORCHDYNAMO_DISABLE'] = '1'
        if hasattr(torch, '_dynamo'):
            torch._dynamo.config.suppress_errors = True
            torch._dynamo.reset()
        
        logger.info(f"🔍 Ouroboros search: library={library}")
        
        config = get_config()
        
        # Validate query
        query_mol = Chem.MolFromSmiles(query_smiles)
        if query_mol is None:
            job_manager.fail_job(job_id, "Invalid SMILES string")
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="ouroboros",
                num_results=0,
                results=[],
                error="Invalid SMILES string"
            )
        
        query_canonical = Chem.MolToSmiles(query_mol)
        
        # Try to use cached features first
        cache_data = feature_cache.get_cache(library, "ouroboros")
        
        if cache_data is not None:
            logger.info(f"📦 Using cached Ouroboros embeddings for {library} ({len(cache_data['smiles_list'])} molecules)")
            
            # Compute query embedding
            import sys
            from pathlib import Path
            model_path = str(config.get_model_path())
            sys.path.insert(0, str(Path(model_path).parent.parent / "ouroboros"))
            
            from model.Ouroboros import Ouroboros
            
            ouroboros_model = Ouroboros(
                model_name=model_path,
                batch_size=128,
                predictor_info={},
                driver=None,
                mol4seed=True,
                driver_params={}
            )
            
            query_embedding = ouroboros_model.encode([query_canonical])
            if hasattr(query_embedding, 'detach'):
                query_embedding = query_embedding.detach().cpu().numpy()
            elif hasattr(query_embedding, 'cpu'):
                query_embedding = query_embedding.cpu().numpy()
            
            # Fast vectorized cosine similarity
            lib_features = cache_data['features']
            lib_smiles = cache_data['smiles_list']
            
            # Normalize embeddings for cosine similarity
            query_norm = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
            lib_norm = lib_features / np.linalg.norm(lib_features, axis=1, keepdims=True)
            
            # Cosine similarity = dot product of normalized vectors
            similarities = np.dot(lib_norm, query_norm.T).flatten()
            
            # Get top_k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for rank, idx in enumerate(top_indices):
                results.append(LibrarySearchResult(
                    smiles=lib_smiles[idx],
                    name=None,
                    similarity=float(similarities[idx]),
                    rank=rank + 1
                ))
            
            # Build response
            response = LibrarySearchResponse(
                status="success",
                query_smiles=query_smiles,
                library=library,
                method="ouroboros",
                num_results=len(results),
                results=results,
                job_id=job_id,
                expires_at=get_expiry_timestamp()
            )
            
            # Complete job with full results for history retrieval
            job_manager.complete_job(
                job_id, 
                result=response.model_dump(), 
                summary=f"Found {len(results)} similar molecules (cached)"
            )
            
            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return response
        
        # Fallback to non-cached search
        logger.info(f"📊 Cache not found for {library}_ouroboros, computing embeddings on the fly...")
        
        library_path = config.datasets_dir / "compound_library" / f"{library}.csv"
        
        # Also check Generator folder
        if not library_path.exists():
            library_path = config.datasets_dir / "Generator" / f"{library}.csv"
        
        if not library_path.exists():
            job_manager.fail_job(job_id, f"Library not found: {library}")
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="ouroboros",
                num_results=0,
                results=[],
                error=f"Library not found: {library}"
            )
        
        # Load library with encoding fallback
        encodings_to_try = ['utf-8', 'latin-1', 'gbk', 'cp1252', 'iso-8859-1']
        df = None
        for encoding in encodings_to_try:
            try:
                df = pd.read_csv(library_path, encoding=encoding)
                logger.info(f"📊 Loaded library with {len(df)} rows using {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        if df is None:
            job_manager.fail_job(job_id, "Failed to read library file")
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="ouroboros",
                num_results=0,
                results=[],
                error="Failed to read library file with any supported encoding"
            )
        
        # Find columns
        smiles_col = None
        for col in ['SMILES', 'smiles', 'Smiles']:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col is None:
            smiles_col = df.columns[0]
        
        name_col = None
        for col in ['Name', 'name', 'NAME', 'Title', 'title', 'TITLE', 
                    'Compound', 'compound', 'COMPOUND', 'CompoundName', 'compound_name',
                    'Molecule', 'molecule', 'MOLECULE', 'MoleculeName', 'molecule_name',
                    'ID', 'id', 'DATAID', 'CAS', 'cas', 'ChEMBL', 'chembl']:
            if col in df.columns:
                name_col = col
                break
        
        target_smiles_list = df[smiles_col].dropna().astype(str).tolist()
        
        logger.info(f"📊 Found {len(target_smiles_list)} SMILES in library, computing embeddings...")
        
        # Use Ouroboros batch similarity with GPU
        result = batch_similarity(
            query_smiles=query_smiles,
            target_smiles_list=target_smiles_list,
            fingerprint="ouroboros",
            top_k=top_k
        )
        
        logger.info(f"📊 Batch similarity result: error={result.get('error')}, num_results={len(result.get('results', []))}")
        
        if result.get("error"):
            job_manager.fail_job(job_id, result["error"])
            return LibrarySearchResponse(
                status="error",
                query_smiles=query_smiles,
                library=library,
                method="ouroboros",
                num_results=0,
                results=[],
                error=result["error"]
            )
        
        # Map results back to names
        smiles_to_name = {}
        if name_col:
            for idx, row in df.iterrows():
                smi = str(row[smiles_col]) if not pd.isna(row[smiles_col]) else None
                name = str(row[name_col]) if not pd.isna(row.get(name_col)) else None
                if smi:
                    smiles_to_name[smi] = name
        
        results = []
        for i, item in enumerate(result.get("results", [])):
            results.append(LibrarySearchResult(
                smiles=item["smiles"],
                name=smiles_to_name.get(item["smiles"]),
                similarity=item["similarity"],
                rank=i + 1
            ))
        
        # Build response
        response = LibrarySearchResponse(
            status="success",
            query_smiles=query_smiles,
            library=library,
            method="ouroboros",
            num_results=len(results),
            results=results,
            job_id=job_id,
            expires_at=get_expiry_timestamp()
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job_id, 
            result=response.model_dump(), 
            summary=f"Found {len(results)} similar molecules using Ouroboros"
        )
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return response
        
    except Exception as e:
        import traceback
        logger.error(f"❌ Ouroboros search error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        job_manager.fail_job(job_id, str(e))
        return LibrarySearchResponse(
            status="error",
            query_smiles=query_smiles,
            library=library,
            method="ouroboros",
            num_results=0,
            results=[],
            error=str(e)
        )


# ============================================================================
# Cached Similarity Search (Fast)
# ============================================================================

class CachedSearchRequest(BaseModel):
    """Cached similarity search request."""
    smiles: str = Field(..., description="Query SMILES string")
    library: str = Field(default="MolGlueDB", description="Library name")
    feature_type: str = Field(default="morgan", description="Feature type: morgan or ouroboros")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results")


class CachedSearchResponse(BaseModel):
    """Cached search response."""
    status: str
    query_smiles: str
    library: str
    feature_type: str
    total_molecules: int
    num_results: int
    cached: bool
    results: List[LibrarySearchResult]
    job_id: Optional[str] = None
    error: Optional[str] = None


@router.post(
    "/cached-search",
    response_model=CachedSearchResponse,
    summary="Cached Similarity Search (Fast)",
    description="""
    Fast similarity search using pre-computed feature cache.
    
    This endpoint uses pre-computed molecular fingerprints or Ouroboros embeddings
    for extremely fast similarity searches. If cache doesn't exist, it will be
    computed on first use.
    
    **Feature types:**
    - morgan: Morgan/ECFP fingerprints (Tanimoto similarity)
    - ouroboros: Neural embeddings (Cosine similarity)
    
    **Performance:**
    - First run: ~30-60s (computing cache)
    - Subsequent runs: <1s
    
    To pre-compute caches, use `/utils/cache/precompute` endpoint.
    """
)
async def cached_similarity_search(request: CachedSearchRequest):
    """Fast similarity search using cached features."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.SIMILARITY_SEARCH.value,
        details={
            "name": f"Cached Search: {request.library}",
            "description": f"Fast cached search in {request.library}",
            "query_smiles": request.smiles[:50],
            "library": request.library,
            "feature_type": request.feature_type
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    try:
        from ouroboros_agent.core.feature_cache import feature_cache
        
        result = feature_cache.similarity_search_cached(
            query_smiles=request.smiles,
            library=request.library,
            feature_type=request.feature_type,
            top_k=request.top_k
        )
        
        if result.get("error"):
            job_manager.fail_job(job.id, result["error"])
            return CachedSearchResponse(
                status="error",
                query_smiles=request.smiles,
                library=request.library,
                feature_type=request.feature_type,
                total_molecules=0,
                num_results=0,
                cached=False,
                results=[],
                error=result["error"]
            )
        
        # Convert results to LibrarySearchResult
        results = [
            LibrarySearchResult(
                smiles=item["smiles"],
                name=None,
                similarity=item["similarity"],
                rank=item["rank"]
            )
            for item in result.get("results", [])
        ]
        
        # Build response
        response = CachedSearchResponse(
            status="success",
            query_smiles=result.get("query_smiles", request.smiles),
            library=request.library,
            feature_type=request.feature_type,
            total_molecules=result.get("total_molecules", 0),
            num_results=len(results),
            cached=result.get("cached", True),
            results=results,
            job_id=job.id
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job.id, 
            result=response.model_dump(), 
            summary=f"Found {len(results)} similar molecules (cached)"
        )
        
        return response
        
    except Exception as e:
        import traceback
        logger.error(f"Cached search error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        job_manager.fail_job(job.id, str(e))
        return CachedSearchResponse(
            status="error",
            query_smiles=request.smiles,
            library=request.library,
            feature_type=request.feature_type,
            total_molecules=0,
            num_results=0,
            cached=False,
            results=[],
            error=str(e)
        )


class PharmProfilerSimpleRequest(BaseModel):
    """Simplified PharmProfiler request."""
    profile_smiles: Union[str, List[str]] = Field(..., description="Profile SMILES - single string or list of active compounds")
    library: str = Field(default="MolGlueDB", description="Library to screen")
    top_k: int = Field(default=100, ge=1, le=1000, description="Number of hits to return")
    model_name: str = Field(default="Ouroboros_M1c", description="Ouroboros model")


class PharmProfilerSimpleResponse(BaseModel):
    """Simplified PharmProfiler response."""
    status: str
    library: str
    num_profile_molecules: int
    num_hits: int
    hits: List[LibrarySearchResult]
    job_id: Optional[str] = None
    error: Optional[str] = None


@router.post(
    "/pharm-profiler-simple",
    response_model=PharmProfilerSimpleResponse,
    summary="Simplified PharmProfiler Screening",
    description="""
    Perform PharmProfiler virtual screening with a list of active compounds.
    
    This is Ouroboros's core virtual screening feature. It uses the pharmacological
    profile of known active compounds to find similar molecules in the library.
    """
)
async def pharm_profiler_simple(request: PharmProfilerSimpleRequest):
    """Run simplified PharmProfiler screening."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.PHARM_PROFILER.value,
        details={
            "name": f"PharmProfiler Simple: {request.library}",
            "description": f"Screening {request.library} with profile molecules",
            "library": request.library,
            "top_k": request.top_k
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    try:
        import pandas as pd
        import numpy as np
        from rdkit import Chem
        
        config = get_config()
        library_path = config.datasets_dir / "compound_library" / f"{request.library}.csv"
        
        if not library_path.exists():
            job_manager.fail_job(job.id, f"Library not found: {request.library}")
            return PharmProfilerSimpleResponse(
                status="error",
                library=request.library,
                num_profile_molecules=0,
                num_hits=0,
                hits=[],
                error=f"Library not found: {request.library}"
            )
        
        # Handle both single string and list input
        if isinstance(request.profile_smiles, str):
            profile_list = [request.profile_smiles]
        else:
            profile_list = request.profile_smiles
        
        # Validate profile molecules
        valid_profile = []
        for smi in profile_list:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                valid_profile.append(Chem.MolToSmiles(mol))
        
        if not valid_profile:
            return PharmProfilerSimpleResponse(
                status="error",
                library=request.library,
                num_profile_molecules=0,
                num_hits=0,
                hits=[],
                error="No valid SMILES in profile"
            )
        
        # Load library
        df = pd.read_csv(library_path)
        
        # Find columns
        smiles_col = None
        for col in ['SMILES', 'smiles', 'Smiles']:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col is None:
            smiles_col = df.columns[0]
        
        name_col = None
        for col in ['Name', 'name', 'NAME', 'Title', 'title', 'TITLE', 
                    'Compound', 'compound', 'COMPOUND', 'CompoundName', 'compound_name',
                    'Molecule', 'molecule', 'MOLECULE', 'MoleculeName', 'molecule_name',
                    'ID', 'id', 'DATAID', 'CAS', 'cas', 'ChEMBL', 'chembl']:
            if col in df.columns:
                name_col = col
                break
        
        # Calculate average similarity to profile for each library molecule
        from ouroboros_agent.core.screening import batch_similarity
        
        library_smiles = df[smiles_col].dropna().astype(str).tolist()[:1000]
        
        # For each library molecule, calculate max similarity to any profile molecule
        all_hits = {}
        for profile_smi in valid_profile:
            result = batch_similarity(
                query_smiles=profile_smi,
                target_smiles_list=library_smiles,
                fingerprint="ouroboros",
                top_k=len(library_smiles)
            )
            
            if result.get("results"):
                for item in result["results"]:
                    smi = item["smiles"]
                    sim = item["similarity"]
                    if smi not in all_hits or all_hits[smi] < sim:
                        all_hits[smi] = sim
        
        # Sort by score
        sorted_hits = sorted(all_hits.items(), key=lambda x: x[1], reverse=True)
        top_hits = sorted_hits[:request.top_k]
        
        # Map to names
        smiles_to_name = {}
        if name_col:
            for idx, row in df.iterrows():
                smi = str(row[smiles_col]) if not pd.isna(row[smiles_col]) else None
                name = str(row[name_col]) if not pd.isna(row.get(name_col)) else None
                if smi:
                    smiles_to_name[smi] = name
        
        hits = [
            LibrarySearchResult(
                smiles=smi,
                name=smiles_to_name.get(smi),
                similarity=score,
                rank=i + 1
            )
            for i, (smi, score) in enumerate(top_hits)
        ]
        
        # Build response
        response = PharmProfilerSimpleResponse(
            status="success",
            library=request.library,
            num_profile_molecules=len(valid_profile),
            num_hits=len(hits),
            hits=hits,
            job_id=job.id
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job.id, 
            result=response.model_dump(), 
            summary=f"Found {len(hits)} hits in {request.library}"
        )
        
        return response
        
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        return PharmProfilerSimpleResponse(
            status="error",
            library=request.library,
            num_profile_molecules=0,
            num_hits=0,
            hits=[],
            job_id=job.id,
            error=str(e)
        )
