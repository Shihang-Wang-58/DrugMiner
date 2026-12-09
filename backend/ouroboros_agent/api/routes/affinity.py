"""
API routes for Boltz2 binding affinity prediction.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Optional

from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
from ouroboros_agent.api.schemas import (
    AffinityPredictionRequest,
    AffinityPredictionResponse,
    BatchAffinityRequest,
    BatchAffinityResponse,
    AffinityResultItem,
    Boltz2StatusResponse,
    ErrorResponse
)
from ouroboros_agent.core.boltz_affinity import (
    predict_affinity,
    batch_predict_affinity,
    rank_ligands_by_affinity,
    check_boltz_installation
)
from ouroboros_agent.core.email_service import send_affinity_results_email

router = APIRouter(prefix="/affinity", tags=["Binding Affinity Prediction"])


def interpret_affinity(affinity_value: float, probability: float) -> str:
    """
    Generate human-readable interpretation of affinity prediction.
    
    Args:
        affinity_value: log10(IC50) in μM
        probability: Binder probability (0-1)
    
    Returns:
        Interpretation string
    """
    # Interpret probability
    if probability > 0.8:
        prob_text = "high confidence binder"
    elif probability > 0.5:
        prob_text = "likely binder"
    elif probability > 0.3:
        prob_text = "possible binder"
    else:
        prob_text = "unlikely to bind"
    
    # Interpret affinity value
    if affinity_value < -2:
        aff_text = "very strong binder (sub-nanomolar)"
    elif affinity_value < 0:
        aff_text = "strong binder (nanomolar)"
    elif affinity_value < 2:
        aff_text = "moderate binder (micromolar)"
    else:
        aff_text = "weak binder or inactive"
    
    return f"{prob_text}, {aff_text}"


@router.get(
    "/status",
    response_model=Boltz2StatusResponse,
    summary="Check Boltz2 Installation Status",
    description="Check if Boltz2 is properly installed and available for affinity prediction."
)
async def get_boltz2_status():
    """Check Boltz2 installation status."""
    status = check_boltz_installation()
    return Boltz2StatusResponse(**status)


@router.post(
    "/predict",
    response_model=AffinityPredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Predict Binding Affinity",
    description="""
    Predict binding affinity between a protein and ligand using Boltz2.
    
    **Output interpretation:**
    - `affinity_pred_value`: log10(IC50) in μM. Lower values = stronger binding.
      - < -2: Sub-nanomolar (very strong)
      - -2 to 0: Nanomolar (strong)
      - 0 to 2: Micromolar (moderate)
      - > 2: Weak/inactive
    
    - `affinity_probability_binary`: Probability of being a binder (0-1).
      Use this for hit discovery (active vs inactive classification).
    
    - `pIC50_kcal_mol`: Converted to standard pIC50 in kcal/mol.
    
    **Note:** This prediction requires significant compute time (1-10 minutes per ligand).
    For multiple ligands, use the batch endpoint.
    """
)
async def predict_binding_affinity(request: AffinityPredictionRequest):
    """Predict binding affinity using Boltz2."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.AFFINITY_PREDICTION.value,
        details={
            "name": f"Affinity Prediction",
            "description": f"Predicting binding affinity for single ligand",
            "ligand_smiles": request.ligand_smiles[:50] + "..." if len(request.ligand_smiles) > 50 else request.ligand_smiles
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    # Check installation
    status = check_boltz_installation()
    if not status["installed"]:
        job_manager.fail_job(job.id, f"Boltz2 not available: {status.get('error', 'Unknown error')}")
        raise HTTPException(
            status_code=500,
            detail=f"Boltz2 not available: {status.get('error', 'Unknown error')}"
        )
    
    try:
        result = predict_affinity(
            protein_sequence=request.protein_sequence,
            ligand_smiles=request.ligand_smiles,
            use_msa_server=request.use_msa_server,
            recycling_steps=request.recycling_steps,
            diffusion_samples=request.diffusion_samples,
            diffusion_samples_affinity=request.diffusion_samples_affinity,
            device=request.device
        )
        
        if result.error:
            job_manager.fail_job(job.id, result.error)
            return AffinityPredictionResponse(
                status="error",
                smiles=request.ligand_smiles,
                message=result.error
            )
        
        interpretation = interpret_affinity(
            result.affinity_pred_value,
            result.affinity_probability_binary
        )
        
        # Build response
        response = AffinityPredictionResponse(
            status="success",
            smiles=result.smiles,
            affinity_pred_value=result.affinity_pred_value,
            affinity_probability_binary=result.affinity_probability_binary,
            pIC50_kcal_mol=result.pIC50_kcal_mol,
            confidence_score=result.confidence_score,
            interpretation=interpretation
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job.id, 
            result=response.model_dump(), 
            summary=f"Affinity: {result.affinity_pred_value:.3f}"
        )
        
        return response
        
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/batch",
    response_model=BatchAffinityResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Batch Affinity Prediction",
    description="""
    Predict binding affinity for multiple ligands against a single protein target.
    
    Results are automatically ranked by affinity (strongest binders first).
    
    **Use cases:**
    - Virtual screening of compound libraries
    - Lead optimization ranking
    - Hit-to-lead prioritization
    
    **Email Notification:**
    Optionally provide `notification_email` to receive results via email when complete.
    
    **Note:** Processing time scales with the number of ligands. 
    For large libraries, consider splitting into batches.
    """
)
async def batch_affinity_prediction(request: BatchAffinityRequest, background_tasks: BackgroundTasks):
    """Batch predict binding affinity using Boltz2."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.AFFINITY_PREDICTION.value,
        details={
            "name": f"Batch Affinity Prediction",
            "description": f"Predicting binding affinity for {len(request.ligand_smiles_list)} ligands",
            "num_ligands": len(request.ligand_smiles_list),
            "protein_name": request.protein_name or "Unknown"
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    # Check installation
    status = check_boltz_installation()
    if not status["installed"]:
        job_manager.fail_job(job.id, f"Boltz2 not available: {status.get('error', 'Unknown error')}")
        raise HTTPException(
            status_code=500,
            detail=f"Boltz2 not available: {status.get('error', 'Unknown error')}"
        )
    
    if len(request.ligand_smiles_list) > 100:
        job_manager.fail_job(job.id, "Maximum 100 ligands per batch")
        raise HTTPException(
            status_code=400,
            detail="Maximum 100 ligands per batch. Please split your request."
        )
    
    try:
        results = batch_predict_affinity(
            protein_sequence=request.protein_sequence,
            ligand_smiles_list=request.ligand_smiles_list,
            use_msa_server=request.use_msa_server,
            recycling_steps=request.recycling_steps,
            diffusion_samples_affinity=request.diffusion_samples_affinity,
            device=request.device
        )
        
        # Rank by affinity (lower = better)
        ranked_results = rank_ligands_by_affinity(
            results,
            sort_by="affinity_pred_value",
            ascending=True
        )
        
        # Convert to response format and take top_k
        result_items = []
        for i, r in enumerate(ranked_results[:request.top_k]):
            result_items.append(AffinityResultItem(
                rank=i + 1,
                smiles=r.smiles,
                affinity_pred_value=r.affinity_pred_value,
                affinity_probability_binary=r.affinity_probability_binary,
                pIC50_kcal_mol=r.pIC50_kcal_mol,
                confidence_score=r.confidence_score,
                error=r.error
            ))
        
        successful = sum(1 for r in results if r.error is None)
        failed = len(results) - successful
        
        response_data = BatchAffinityResponse(
            status="success",
            job_id=job.id,
            protein_sequence=request.protein_sequence[:50] + "..." if len(request.protein_sequence) > 50 else request.protein_sequence,
            total_ligands=len(request.ligand_smiles_list),
            successful=successful,
            failed=failed,
            results=result_items,
            sort_by="affinity_pred_value (ascending, lower=stronger)"
        )
        
        # Complete job with full results for history retrieval
        job_manager.complete_job(
            job.id, 
            result=response_data.model_dump(), 
            summary=f"Affinity prediction: {successful} successful, {failed} failed"
        )
        
        # Send email notification if requested
        if request.notification_email:
            background_tasks.add_task(
                send_affinity_results_email,
                request.notification_email,
                response_data.model_dump(),
                request.protein_name
            )
        
        return response_data
        
    except Exception as e:
        job_manager.fail_job(job.id, str(e))
        raise HTTPException(status_code=500, detail=str(e))
