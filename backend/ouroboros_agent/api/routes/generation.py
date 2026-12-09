"""
API routes for molecular generation.
"""

import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from fastapi import APIRouter, HTTPException
from typing import Optional
import traceback

# 设置日志
logger = logging.getLogger(__name__)

# Thread pool for running sync operations
_thread_pool = ThreadPoolExecutor(max_workers=8)

# Beijing timezone (UTC+8) and default expiry
BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_EXPIRY_HOURS = 48

def get_expiry_timestamp() -> str:
    """Get the expiry timestamp (48 hours from now in Beijing time)."""
    now = datetime.now(BEIJING_TZ)
    expires = now + timedelta(hours=DEFAULT_EXPIRY_HOURS)
    return expires.isoformat()

from ouroboros_agent.api.schemas import (
    CheckMoleculeRequest,
    CheckMoleculeResponse,
    ExplorationRequest,
    ExplorationResponse,
    MigrationRequest,
    MigrationResponse,
    FusionRequest,
    FusionResponse,
    ErrorResponse
)
from ouroboros_agent.core.generation import (
    check_molecule_reconstruction,
    chemical_exploration,
    chemical_migration,
    chemical_fusion
)
from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
from ouroboros_agent.core.progress import progress_tracker, TaskStage
from ouroboros_agent.config import get_config

router = APIRouter(prefix="/generation", tags=["Molecular Generation"])


@router.post(
    "/check",
    response_model=CheckMoleculeResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Check Molecule Reconstruction",
    description="""
    Check if Ouroboros can reconstruct a molecule from its encoding.
    
    This is useful to verify that the chemical space around a molecule
    is well modeled before using it for generation tasks.
    
    A similarity > 0.9 indicates excellent reconstruction, while < 0.8
    suggests caution is needed for generation tasks.
    """
)
async def check_molecule(request: CheckMoleculeRequest):
    """Check molecule reconstruction ability."""
    # Create job
    job = job_manager.create_job(
        job_type=JobType.MOLECULE_GENERATION.value,
        details={
            "name": f"Check: {request.job_name}",
            "description": f"Checking molecule reconstruction for {request.smiles[:30]}...",
            "smiles": request.smiles,
            "model_name": request.model_name
        }
    )
    
    # Create progress task
    task_id = progress_tracker.create_task(
        task_id=f"check_{job.id}",
        description="Checking molecule reconstruction"
    )
    
    try:
        config = get_config()
        model_path = config.get_model_path(request.model_name)
        
        # Update progress - loading model
        progress_tracker.update(task_id, 33, "Loading Ouroboros model...", TaskStage.LOADING_MODEL.value)
        
        result = check_molecule_reconstruction(
            smiles=request.smiles,
            model_path=str(model_path),
            job_name=request.job_name
        )
        
        # Update progress - complete
        progress_tracker.update(task_id, 100, "Check completed", TaskStage.COMPLETED.value)
        progress_tracker.complete_task(task_id, {"best_similarity": result["best_similarity"]})
        
        # Update job
        job_manager.complete_job(
            job.id,
            results_path=result["results_path"],
            summary=f"Best similarity: {result['best_similarity']:.3f}"
        )
        
        return CheckMoleculeResponse(
            status="success",
            original_smiles=result["original_smiles"],
            results_path=result["results_path"],
            reconstructed=result["reconstructed"],
            similarities=result["similarities"],
            best_similarity=result["best_similarity"],
            recommendation=result["recommendation"]
        )
        
    except ValueError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/exploration",
    response_model=ExplorationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Chemical Exploration",
    description="""
    Explore chemical space from a starting molecule.
    
    Modes:
    - **scaffold_hopping**: Generate molecules with similar pharmacophore 
      profiles but diverse 2D structures
    - **directional_optimization**: Optimize molecular properties using
      trained predictors as navigators
    - **directional_scaffold_hopping**: Combine both strategies
    - **stochastic_propagation**: Random walk in encoding space
    """
)
async def explore(request: ExplorationRequest):
    """Perform chemical exploration."""
    # Create job
    job = job_manager.create_job(
        job_type=JobType.MOLECULE_GENERATION.value,
        details={
            "name": f"Exploration: {request.job_name}",
            "description": f"Chemical exploration in {request.mode.value} mode",
            "start_smiles": request.start_smiles,
            "mode": request.mode.value,
            "model_name": request.model_name,
            "steps": request.steps,
            "replica_num": request.replica_num
        }
    )
    
    # Create progress task
    task_id = progress_tracker.create_task(
        task_id=f"exploration_{job.id}",
        description=f"Chemical exploration ({request.mode.value})"
    )
    
    try:
        config = get_config()
        model_path = config.get_model_path(request.model_name)
        
        # Update progress - loading model
        progress_tracker.update(task_id, 10, "Loading Ouroboros model...", TaskStage.LOADING_MODEL.value)
        
        result = chemical_exploration(
            start_smiles=request.start_smiles,
            model_path=str(model_path),
            job_name=request.job_name,
            mode=request.mode.value,
            navigator_properties=request.navigator_properties,
            optimizer=request.optimizer.value,
            replica_num=request.replica_num,
            steps=request.steps,
            step_interval=request.step_interval,
            loud=request.loud,
            temperature=request.temperature,
            learning_rate=request.learning_rate
        )
        
        # Update progress - complete
        progress_tracker.update(task_id, 100, "Exploration completed", TaskStage.COMPLETED.value)
        progress_tracker.complete_task(task_id, {"num_generated": result["num_generated"]})
        
        # Update job
        job_manager.complete_job(
            job.id,
            results_path=result["results_path"],
            summary=f"Generated {result['num_generated']} molecules, {result['unique_molecules']} unique"
        )
        
        return ExplorationResponse(
            status="success",
            job_id=job.id,
            results_path=result["results_path"],
            num_generated=result["num_generated"],
            unique_molecules=result["unique_molecules"],
            top_similarities=result["top_similarities"],
            properties_optimized=result["properties_optimized"]
        )
        
    except ValueError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/migration",
    response_model=MigrationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Chemical Migration",
    description="""
    Perform chemical migration from start molecule towards reference molecule.
    
    This observes the transformation of chemical structures in the
    encoding space. If no start molecule is provided, migration starts
    from the center of encoding space with noise.
    
    Modes:
    - **migration**: Direct migration towards reference
    - **restricted_migration**: Migration with property constraints
    """
)
async def migrate(request: MigrationRequest):
    """Perform chemical migration."""
    # Create job
    job = job_manager.create_job(
        job_type=JobType.MOLECULE_GENERATION.value,
        details={
            "name": f"Migration: {request.job_name}",
            "description": f"Chemical migration in {request.mode.value} mode",
            "ref_smiles": request.ref_smiles,
            "start_smiles": request.start_smiles,
            "mode": request.mode.value,
            "model_name": request.model_name,
            "steps": request.steps
        }
    )
    
    # Create progress task
    task_id = progress_tracker.create_task(
        task_id=f"migration_{job.id}",
        description=f"Chemical migration ({request.mode.value})"
    )
    
    try:
        config = get_config()
        model_path = config.get_model_path(request.model_name)
        
        # Update progress - loading model
        progress_tracker.update(task_id, 10, "Loading Ouroboros model...", TaskStage.LOADING_MODEL.value)
        
        result = chemical_migration(
            ref_smiles=request.ref_smiles,
            model_path=str(model_path),
            job_name=request.job_name,
            start_smiles=request.start_smiles,
            mode=request.mode.value,
            navigator_properties=request.navigator_properties,
            mol4seed=request.mol4seed,
            optimizer=request.optimizer.value,
            replica_num=request.replica_num,
            steps=request.steps,
            step_interval=request.step_interval,
            loud=request.loud,
            temperature=request.temperature,
            learning_rate=request.learning_rate
        )
        
        # Update progress - complete
        progress_tracker.update(task_id, 100, "Migration completed", TaskStage.COMPLETED.value)
        progress_tracker.complete_task(task_id, {"final_similarity": result["final_similarity"]})
        
        # Update job
        job_manager.complete_job(
            job.id,
            results_path=result["results_path"],
            summary=f"Generated {result['num_generated']} molecules, final similarity: {result['final_similarity']:.3f}"
        )
        
        return MigrationResponse(
            status="success",
            job_id=job.id,
            results_path=result["results_path"],
            num_generated=result["num_generated"],
            trajectory_similarities=result["trajectory_similarities"],
            final_similarity=result["final_similarity"]
        )
        
    except ValueError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/fusion",
    response_model=FusionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Chemical Fusion",
    description="""
    Fuse molecules from multiple target groups to create chimeras.
    
    This integrates molecules with multiple phenotypes or targets,
    producing chimeric molecules that combine properties of both groups.
    
    Currently supports fusion between exactly 2 groups of molecules.
    """
)
async def fuse(request: FusionRequest):
    """Perform chemical fusion."""
    # Create job
    job = job_manager.create_job(
        job_type=JobType.MOLECULE_GENERATION.value,
        details={
            "name": f"Fusion: {request.job_name}",
            "description": f"Chemical fusion of {len(request.fusion_targets)} targets",
            "probe_dataset_path": request.probe_dataset_path,
            "fusion_targets": request.fusion_targets,
            "model_name": request.model_name,
            "steps": request.steps
        }
    )
    
    # Create progress task
    task_id = progress_tracker.create_task(
        task_id=f"fusion_{job.id}",
        description="Chemical fusion"
    )
    
    try:
        config = get_config()
        model_path = config.get_model_path(request.model_name)
        
        # Update progress - loading model
        progress_tracker.update(task_id, 10, "Loading Ouroboros model...", TaskStage.LOADING_MODEL.value)
        
        result = chemical_fusion(
            probe_dataset_path=request.probe_dataset_path,
            fusion_targets=request.fusion_targets,
            model_path=str(model_path),
            job_name=request.job_name,
            smiles_column=request.smiles_column,
            target_column=request.target_column,
            id_column=request.id_column,
            predictor_constraints=request.predictor_constraints,
            fusion_temperature=request.fusion_temperature,
            optimizer=request.optimizer.value,
            replica_num=request.replica_num,
            steps=request.steps
        )
        
        # Update progress - complete
        progress_tracker.update(task_id, 100, "Fusion completed", TaskStage.COMPLETED.value)
        progress_tracker.complete_task(task_id, {"num_generated": result["num_generated"]})
        
        # Update job
        job_manager.complete_job(
            job.id,
            results_path=result["results_path"],
            summary=f"Generated {result['num_generated']} fusion molecules from {result['target_1']} and {result['target_2']}"
        )
        
        return FusionResponse(
            status="success",
            results_path=result["results_path"],
            matrix_path=result["matrix_path"],
            num_generated=result["num_generated"],
            target_1=result["target_1"],
            target_2=result["target_2"],
            target_1_molecules=result["target_1_molecules"],
            target_2_molecules=result["target_2_molecules"],
            top_scores=result["top_scores"]
        )
        
    except ValueError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        progress_tracker.fail_task(task_id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Simplified Generation Endpoints for Frontend (Using Real Ouroboros Model)
# ============================================================================

from pydantic import BaseModel, Field
from typing import List, Optional as Opt
import warnings


class SimpleGenerationRequest(BaseModel):
    """Simplified generation request for frontend."""
    mode: str = Field(default="scaffold_hopping", description="Generation mode: scaffold_hopping, optimization, random_walk, migration, fusion")
    num_molecules: int = Field(default=10, ge=1, le=100, description="Number of molecules to generate")
    seed_smiles: Opt[str] = Field(default=None, description="Seed SMILES for generation")
    target_smiles: Opt[str] = Field(default=None, description="Target SMILES for migration mode")
    # Fusion mode parameters
    fusion_smiles_group1: Opt[List[str]] = Field(default=None, description="First group of SMILES for fusion (Target 1)")
    fusion_smiles_group2: Opt[List[str]] = Field(default=None, description="Second group of SMILES for fusion (Target 2)")
    fusion_group1_name: Opt[str] = Field(default="Target1", description="Name for first fusion group")
    fusion_group2_name: Opt[str] = Field(default="Target2", description="Name for second fusion group")
    model_name: str = Field(default="Ouroboros_M1c", description="Model name")
    navigator_properties: Opt[List[str]] = Field(default=None, description="Properties to optimize")
    # Advanced parameters
    replica_num: int = Field(default=10, ge=1, le=100, description="Number of replicas for generation")
    steps: int = Field(default=600, ge=100, le=1200, description="Number of optimization steps")
    temperature: float = Field(default=0.6, ge=0.1, le=1.0, description="Sampling temperature")
    loud: float = Field(default=0.4, ge=0.1, le=0.8, description="Noise level for exploration")
    learning_rate: float = Field(default=3e-5, ge=1e-5, le=1e-4, description="Learning rate for optimization")
    notification_email: Opt[str] = Field(default=None, description="Email for result notification")


class GeneratedMolecule(BaseModel):
    """A generated molecule."""
    smiles: str
    rank: int
    similarity: Opt[float] = None
    sa_score: Opt[float] = None


class SimpleGenerationResponse(BaseModel):
    """Simplified generation response."""
    status: str
    mode: str
    num_generated: int
    molecules: List[GeneratedMolecule]
    job_id: Opt[str] = None
    expires_at: Opt[str] = None
    error: Opt[str] = None


@router.post(
    "/simple",
    response_model=SimpleGenerationResponse,
    summary="Simple Molecule Generation using Ouroboros",
    description="""
    Generate molecules using the Ouroboros model.
    
    **Modes**:
    - **scaffold_hopping**: Generate molecules with similar pharmacophore profiles but diverse structures
    - **optimization**: Directional optimization of molecular properties
    - **random_walk**: Stochastic exploration from seed molecule
    - **migration**: Migrate from seed molecule towards target molecule
    - **fusion**: Fuse molecules from two target groups to create chimeric molecules
    
    This uses the real Ouroboros generative model for chemical space exploration.
    """
)
async def simple_generation(request: SimpleGenerationRequest):
    """Generate molecules using Ouroboros model (non-blocking)."""
    import os
    import sys
    from pathlib import Path
    
    # Suppress RDKit deprecation warnings
    warnings.filterwarnings("ignore", message=".*DEPRECATION.*MorganGenerator.*")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.MOLECULE_GENERATION.value,
        details={
            "name": f"Simple Generation: {request.mode}",
            "description": f"Generate {request.num_molecules} molecules in {request.mode} mode",
            "mode": request.mode,
            "num_molecules": request.num_molecules,
            "seed_smiles": request.seed_smiles,
            "target_smiles": request.target_smiles,
            "model_name": request.model_name
        }
    )
    
    # Update job status to running
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    # Create progress task
    task_id = progress_tracker.create_task(
        task_id=f"simple_gen_{job.id}",
        description=f"Generating {request.num_molecules} molecules ({request.mode})"
    )
    
    # Run the actual generation in a thread pool to avoid blocking
    loop = asyncio.get_event_loop()
    
    def _generation_sync():
        """Synchronous generation logic that runs in thread pool."""
        try:
            # Get config and model path
            config = get_config()
            model_path = Path(config.models_dir) / request.model_name
            
            if not model_path.exists():
                job_manager.fail_job(job.id, f"Model not found: {request.model_name}")
                progress_tracker.fail_task(task_id, f"Model not found: {request.model_name}")
                return SimpleGenerationResponse(
                    status="error",
                    mode=request.mode,
                    num_generated=0,
                    molecules=[],
                    error=f"Model not found: {request.model_name}"
                )
            
            # Update progress - loading model
            progress_tracker.update(task_id, 10, "Loading Ouroboros model...", TaskStage.LOADING_MODEL.value)
            
            # Validate seed SMILES if required (not for fusion mode)
            if request.mode not in ["random_walk", "fusion"] and not request.seed_smiles:
                job_manager.fail_job(job.id, "seed_smiles is required for this mode")
                progress_tracker.fail_task(task_id, "seed_smiles is required for this mode")
                return SimpleGenerationResponse(
                    status="error",
                    mode=request.mode,
                    num_generated=0,
                    molecules=[],
                    error="seed_smiles is required for this mode"
                )
            
            # Disable torch dynamo to avoid FX tracing compatibility issues
            import torch
            if hasattr(torch, '_dynamo'):
                torch._dynamo.config.suppress_errors = True
                torch._dynamo.reset()
            # Disable torch.compile by setting it to eager mode
            import os as _os
            _os.environ['TORCH_COMPILE_DISABLE'] = '1'
            _os.environ['TORCHDYNAMO_DISABLE'] = '1'
            
            # Import Ouroboros modules
            sys.path.insert(0, str(config.ouroboros_app))
            from model.Ouroboros import Ouroboros
            from utils.chem import cal_SAScore, check_smiles_validity
            
            # Validate SMILES
            if request.seed_smiles:
                if check_smiles_validity(request.seed_smiles) == 'smiles_unvaild':
                    job_manager.fail_job(job.id, "Invalid seed SMILES")
                    progress_tracker.fail_task(task_id, "Invalid seed SMILES")
                    return SimpleGenerationResponse(
                        status="error",
                        mode=request.mode,
                        num_generated=0,
                        molecules=[],
                        error="Invalid seed SMILES"
                    )
            
            molecules = []
            
            # Use parameters from request
            replica_num = request.replica_num
            steps = request.steps
            loud = request.loud
            temperature = request.temperature
            learning_rate = request.learning_rate
            
            # Build predictor info for optimization
            predictor_info = {}
            if request.navigator_properties:
                for prop in request.navigator_properties:
                    predictor_info[prop] = 1.2  # Target value
            
            # Update progress - generating
            progress_tracker.update(task_id, 30, f"Running {request.mode}...", TaskStage.GENERATING.value)
            
            if request.mode == "scaffold_hopping":
                # Scaffold hopping: similar pharmacophore, diverse structure
                ouroboros_model = Ouroboros(
                    model_name=str(model_path),
                    batch_size=128,
                    predictor_info=predictor_info,
                    driver="AdamW",
                    mol4seed=True,
                    driver_params={
                        'replica_num': replica_num,
                        'num_steps_per_replica': steps,
                        'step_interval': 20,
                        'loud': loud,
                        'temperature': temperature,
                        'learning_rate': learning_rate,
                    },
                    flooding=[0.5, 0.7],
                )
                
                results = ouroboros_model.directed_exploration(
                    start_smiles=request.seed_smiles,
                    exploration_obj="scaffold_hopping"
                )
                
            elif request.mode == "optimization":
                # Directional optimization
                ouroboros_model = Ouroboros(
                    model_name=str(model_path),
                    batch_size=128,
                    predictor_info=predictor_info,
                    driver="AdamW",
                    mol4seed=True,
                    driver_params={
                        'replica_num': replica_num,
                        'num_steps_per_replica': steps,
                        'step_interval': 20,
                        'loud': loud,
                        'temperature': temperature,
                        'learning_rate': learning_rate,
                    },
                    flooding=[0.5, 0.7],
                )
                
                results = ouroboros_model.directed_exploration(
                    start_smiles=request.seed_smiles,
                    exploration_obj="directional_optimization" if predictor_info else "scaffold_hopping"
                )
                
            elif request.mode == "random_walk":
                # Stochastic propagation
                if not request.seed_smiles:
                    return SimpleGenerationResponse(
                        status="error",
                        mode=request.mode,
                        num_generated=0,
                        molecules=[],
                        error="seed_smiles is required for random_walk mode"
                    )
                
                ouroboros_model = Ouroboros(
                    model_name=str(model_path),
                    batch_size=128,
                    predictor_info={},
                    driver=None,
                    mol4seed=True,
                    driver_params={}
                )
                
                results = ouroboros_model.stochastic_propagation(
                    request.seed_smiles,
                    temperature=temperature,
                    replica_num=replica_num,
                    num_steps_per_replica=steps,
                    loud=loud
                )
                
            elif request.mode == "migration":
                # Chemical migration towards target
                if not request.target_smiles:
                    return SimpleGenerationResponse(
                        status="error",
                        mode=request.mode,
                        num_generated=0,
                        molecules=[],
                        error="target_smiles is required for migration mode"
                    )
                
                if check_smiles_validity(request.target_smiles) == 'smiles_unvaild':
                    return SimpleGenerationResponse(
                        status="error",
                        mode=request.mode,
                        num_generated=0,
                        molecules=[],
                        error="Invalid target SMILES"
                    )
                
                ouroboros_model = Ouroboros(
                    model_name=str(model_path),
                    batch_size=128,
                    predictor_info=predictor_info,
                    driver="AdamW",
                    mol4seed=True,
                    driver_params={
                        'replica_num': replica_num,
                        'num_steps_per_replica': steps,
                        'step_interval': 20,
                        'loud': loud,
                        'temperature': temperature,
                        'learning_rate': learning_rate,
                    }
                )
                
                results = ouroboros_model.chemical_migration(
                    ref_smiles=request.target_smiles,
                    start_smiles=request.seed_smiles
                )
                
            elif request.mode == "fusion":
                # Chemical fusion: combine molecules from two target groups
                if not request.fusion_smiles_group1 or not request.fusion_smiles_group2:
                    return SimpleGenerationResponse(
                        status="error",
                        mode=request.mode,
                        num_generated=0,
                        molecules=[],
                        error="Both fusion_smiles_group1 and fusion_smiles_group2 are required for fusion mode"
                    )
                
                if len(request.fusion_smiles_group1) < 1 or len(request.fusion_smiles_group2) < 1:
                    return SimpleGenerationResponse(
                        status="error",
                        mode=request.mode,
                        num_generated=0,
                        molecules=[],
                        error="Each fusion group must contain at least 1 molecule"
                    )
                
                # Validate all SMILES in both groups
                for i, smi in enumerate(request.fusion_smiles_group1):
                    if check_smiles_validity(smi) == 'smiles_unvaild':
                        return SimpleGenerationResponse(
                            status="error",
                            mode=request.mode,
                            num_generated=0,
                            molecules=[],
                            error=f"Invalid SMILES in Group 1 at index {i}: {smi[:30]}..."
                        )
                
                for i, smi in enumerate(request.fusion_smiles_group2):
                    if check_smiles_validity(smi) == 'smiles_unvaild':
                        return SimpleGenerationResponse(
                            status="error",
                            mode=request.mode,
                            num_generated=0,
                            molecules=[],
                            error=f"Invalid SMILES in Group 2 at index {i}: {smi[:30]}..."
                        )
                
                group1_name = request.fusion_group1_name or "Target1"
                group2_name = request.fusion_group2_name or "Target2"
                
                ouroboros_model = Ouroboros(
                    model_name=str(model_path),
                    batch_size=128,
                    predictor_info=predictor_info,
                    driver="AdamW",
                    mol4seed=True,
                    driver_params={
                        'replica_num': replica_num,
                        'num_steps_per_replica': steps,
                        'step_interval': 20,
                        'loud': loud,
                        'temperature': temperature,
                        'learning_rate': learning_rate,
                    }
                )
                
                # Perform chemical fusion
                results = ouroboros_model.chemical_fusion(
                    ref_smiles={
                        group1_name: request.fusion_smiles_group1,
                        group2_name: request.fusion_smiles_group2
                    },
                    temperature=temperature
                )
                
            else:
                job_manager.fail_job(job.id, f"Unknown mode: {request.mode}")
                progress_tracker.fail_task(task_id, f"Unknown mode: {request.mode}")
                return SimpleGenerationResponse(
                    status="error",
                    mode=request.mode,
                    num_generated=0,
                    molecules=[],
                    error=f"Unknown mode: {request.mode}. Supported: scaffold_hopping, optimization, random_walk, migration, fusion"
                )
            
            # Update progress - processing results
            progress_tracker.update(task_id, 80, "Processing generated molecules...", TaskStage.POST_PROCESSING.value)
            
            # Log results columns for debugging
            logger.info(f"Results columns: {list(results.columns)}")
            logger.info(f"Results shape: {results.shape}")
            logger.info(f"First 3 rows: {results.head(3).to_dict()}")
            
            # Process results
            results['SAScore'] = results['smiles'].apply(cal_SAScore)
            
            # 检查是否有 Cosine/Score 列，不同模式使用不同的分数列
            if 'Score' in results.columns:
                # Fusion mode uses Score column
                results.sort_values('Score', ascending=False, inplace=True)
            elif 'Cosine' in results.columns:
                results.sort_values('Cosine', ascending=False, inplace=True)
            elif 'similarity' in results.columns:
                results.sort_values('similarity', ascending=False, inplace=True)
            # 如果都没有，按原顺序保持
            
            # Get unique molecules up to requested count
            seen_smiles = set()
            for idx, row in results.iterrows():
                # Handle both dict-like access and attribute access
                smiles_val = None
                for col in ['smiles', 'SMILES', 'Smiles']:
                    if col in results.columns:
                        try:
                            smiles_val = row[col] if isinstance(row, dict) else row.get(col, None)
                            if smiles_val:
                                break
                        except:
                            pass
                
                if not smiles_val:
                    continue
                    
                if smiles_val not in seen_smiles:
                    seen_smiles.add(smiles_val)
                    # 尝试获取相似度值，支持多种列名（包括fusion模式的Score）
                    similarity_val = None
                    for col in ['Score', 'Cosine', 'cosine', 'similarity', 'Similarity']:
                        if col in results.columns:
                            try:
                                val = row[col]
                                if val is not None:
                                    similarity_val = float(val)
                                    break
                            except (ValueError, TypeError, KeyError):
                                pass
                    
                    sa_val = None
                    if 'SAScore' in results.columns:
                        try:
                            sa_val = float(row['SAScore'])
                        except (ValueError, TypeError, KeyError):
                            pass
                    
                    molecules.append(GeneratedMolecule(
                        smiles=smiles_val,
                        rank=len(molecules) + 1,
                        similarity=similarity_val,
                        sa_score=sa_val
                    ))
                    if len(molecules) >= request.num_molecules:
                        break
            
            logger.info(f"Extracted {len(molecules)} molecules from results")
            
            # Update progress - complete
            progress_tracker.update(task_id, 100, "Generation completed", TaskStage.COMPLETED.value)
            progress_tracker.complete_task(task_id, {"num_generated": len(molecules)})
            
            # Build response for job storage
            response_data = {
                "status": "success",
                "mode": request.mode,
                "num_generated": len(molecules),
                "molecules": [{"smiles": m.smiles, "rank": m.rank, "similarity": m.similarity, "sa_score": m.sa_score} for m in molecules],
                "job_id": job.id,
                "expires_at": get_expiry_timestamp()
            }
            
            # Update job with full results for history retrieval
            job_manager.complete_job(
                job.id,
                result=response_data,
                summary=f"Generated {len(molecules)} molecules in {request.mode} mode"
            )
            
            # Send email notification if requested
            if request.notification_email:
                try:
                    from datetime import datetime
                    from ouroboros_agent.core.email_service import email_service
                    
                    current_time = datetime.now().isoformat()
                    results_data = [
                        {
                            'rank': mol.rank,
                            'smiles': mol.smiles,
                            'similarity': mol.similarity if mol.similarity else '',
                            'sa_score': mol.sa_score if mol.sa_score else ''
                        }
                        for mol in molecules
                    ]
                    
                    summary = f"Mode: {request.mode}\nSeed SMILES: {request.seed_smiles or 'N/A'}\nGenerated: {len(molecules)} molecules"
                    if request.target_smiles:
                        summary += f"\nTarget SMILES: {request.target_smiles}"
                    
                    email_service.send_job_notification(
                        recipient=request.notification_email,
                        job_id=job.id,
                        job_type="Molecule Generation",
                        status="COMPLETED",
                        start_time=current_time,
                        end_time=current_time,
                        results_data=results_data,
                        results_filename="generation_results.csv",
                        summary=summary
                    )
                    logger.info(f"📧 Email notification sent to {request.notification_email}")
                except Exception as email_err:
                    logger.warning(f"Failed to send email notification: {email_err}")
            
            return SimpleGenerationResponse(
                status="success",
                mode=request.mode,
                num_generated=len(molecules),
                molecules=molecules,
                job_id=job.id,
                expires_at=get_expiry_timestamp()
            )
            
        except Exception as e:
            # 记录详细错误日志（仅后端可见）
            logger.error(f"Generation error for request: mode={request.mode}, seed={request.seed_smiles[:30] if request.seed_smiles else 'None'}...")
            logger.error(f"Error details: {str(e)}\n{traceback.format_exc()}")
            job_manager.fail_job(job.id, str(e))
            progress_tracker.fail_task(task_id, str(e))
            # 返回给前端的错误信息不包含敏感路径
            safe_error = str(e)
            # 移除路径信息
            if '/' in safe_error or '\\' in safe_error:
                safe_error = safe_error.split('/')[-1].split('\\')[-1]
            return SimpleGenerationResponse(
                status="error",
                mode=request.mode,
                num_generated=0,
                molecules=[],
                error=f"Generation failed: {safe_error}"
            )
    
    # Run sync function in thread pool to avoid blocking
    result = await loop.run_in_executor(_thread_pool, _generation_sync)
    return result
