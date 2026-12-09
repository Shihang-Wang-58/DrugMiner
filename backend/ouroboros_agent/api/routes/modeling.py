"""
API routes for molecular property modeling and prediction.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from typing import Optional

logger = logging.getLogger(__name__)

# Thread pools for running sync operations. Heavy QSAR jobs use one worker so
# uploaded model training queues instead of competing for GPU/CPU resources.
_thread_pool = ThreadPoolExecutor(max_workers=8)
_heavy_pool = ThreadPoolExecutor(max_workers=1)

from ouroboros_agent.api.schemas import (
    TrainModelRequest,
    TrainModelResponse,
    PredictRequest,
    PredictResponse,
    ErrorResponse
)
from ouroboros_agent.core.modeling import train_property_model, predict_properties
from ouroboros_agent.config import get_config
from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
from ouroboros_agent.core.auth import ensure_owner_or_admin, get_current_user
from ouroboros_agent.core.audit import record_audit_event
from ouroboros_agent.core.auth_storage import create_uuid
from ouroboros_agent.core.user_models import create_user_model, get_user_model, list_user_models, soft_delete_user_model, user_model_usage
from ouroboros_agent.core.result_storage import result_storage

router = APIRouter(prefix="/modeling", tags=["Property Modeling"])


@router.post(
    "/train",
    response_model=TrainModelResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Train Property Prediction Model",
    description="""
    Train a molecular property prediction model (QSAR/ADMET).
    
    This endpoint trains a predictor using Ouroboros encoding as the
    molecular representation. Supports both regression and binary
    classification tasks.
    
    The dataset should be pre-split into train/valid/test sets using
    the partition endpoint.
    """
)
async def train_model(request: TrainModelRequest):
    """Train a property prediction model (non-blocking)."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.MODEL_TRAINING.value,
        details={
            "name": f"Model Training: {request.predictor_name}",
            "description": f"Training {request.predictor_name} predictor",
            "predictor_name": request.predictor_name,
            "label_column": request.label_column,
            "epochs": request.epochs
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    def _train_sync():
        """Synchronous training logic."""
        try:
            config = get_config()
            model_path = config.get_model_path(request.model_name)
            
            result = train_property_model(
                dataset_prefix=request.dataset_prefix,
                model_path=str(model_path),
                predictor_name=request.predictor_name,
                smiles_column=request.smiles_column,
                label_column=request.label_column,
                metric=request.metric.value,
                batch_size=request.batch_size,
                learning_rate=request.learning_rate,
                epochs=request.epochs,
                patience=request.patience
            )
            
            # Complete job
            job_manager.complete_job(job.id, result={"model_path": result["model_path"]}, summary=f"Trained {request.predictor_name} predictor")
            
            return TrainModelResponse(
                status="success",
                model_path=result["model_path"],
                metrics=result["metrics"],
                training_info=result["training_info"]
            )
            
        except FileNotFoundError as e:
            job_manager.fail_job(job.id, str(e))
            raise e
        except Exception as e:
            job_manager.fail_job(job.id, str(e))
            raise e
    
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(_thread_pool, _train_sync)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Predict Molecular Properties",
    description="""
    Predict molecular properties using trained predictors.
    
    This endpoint applies all available (or specified) property predictors
    to molecules in the dataset. Predictions include mean values and
    standard deviations when multiple models are available.
    """
)
async def predict(request: PredictRequest):
    """Predict properties for molecules (non-blocking)."""
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.PROPERTY_PREDICTION.value,
        details={
            "name": f"Property Prediction (File)",
            "description": f"Predicting properties from {request.dataset_path}",
            "dataset_path": request.dataset_path,
            "properties": request.properties
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    def _predict_sync():
        """Synchronous prediction logic."""
        try:
            config = get_config()
            model_path = config.get_model_path(request.model_name)
            
            result = predict_properties(
                model_path=str(model_path),
                dataset_path=request.dataset_path,
                smiles_column=request.smiles_column,
                properties=request.properties,
                output_path=request.output_path
            )
            
            # Build response
            response = PredictResponse(
                status="success",
                results_path=result["results_path"],
                properties_predicted=result["properties_predicted"],
                num_molecules=result["num_molecules"],
                predictions_summary=result["predictions_summary"]
            )
            
            # Complete job with full results for history retrieval
            job_manager.complete_job(
                job.id, 
                result=response.model_dump(), 
                summary=f"Predicted {len(result['properties_predicted'])} properties for {result['num_molecules']} molecules"
            )
            
            return response
            
        except FileNotFoundError as e:
            job_manager.fail_job(job.id, str(e))
            raise e
        except ValueError as e:
            job_manager.fail_job(job.id, str(e))
            raise e
        except Exception as e:
            job_manager.fail_job(job.id, str(e))
            raise e
    
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(_thread_pool, _predict_sync)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Simplified Prediction Endpoint for Frontend
# ============================================================================

from pydantic import BaseModel, Field, EmailStr
from typing import List, Optional as Opt, Dict, Any


class SimplePredictRequest(BaseModel):
    """Simple prediction request with SMILES list."""
    smiles_list: List[str] = Field(..., description="List of SMILES strings to predict")
    predictor_name: str = Field(default="Caco2", description="Predictor name to use")
    model_name: str = Field(default="Ouroboros_M1c", description="Ouroboros model name")
    notification_email: Opt[str] = Field(None, description="Email for notification when complete")


class MoleculePrediction(BaseModel):
    """Prediction for a single molecule."""
    smiles: str
    valid: bool
    prediction: Opt[float] = None
    predictions: Dict[str, float] = {}


class SimplePredictResponse(BaseModel):
    """Simple prediction response."""
    status: str
    job_id: Opt[str] = None
    predictor_name: Opt[str] = None
    task_type: Opt[str] = None
    available_properties: List[str] = []
    predictions: List[MoleculePrediction] = []
    error: Opt[str] = None


class PredictorInfo(BaseModel):
    """Information about an available predictor."""
    name: str
    description: str = ""
    task_type: str = ""


class AvailablePredictorsResponse(BaseModel):
    """Response for available predictors."""
    predictors: List[PredictorInfo]
    model_name: str


class QSARTrainingRow(BaseModel):
    """Single user-provided QSAR training row."""
    smiles: str = Field(..., description="Molecule SMILES")
    label: float = Field(..., description="Regression value or classification label")


class QSARTrainRequest(BaseModel):
    """Request for user-uploaded QSAR model training."""
    model_name: str = Field(default="UserQSAR", description="Display name for this user QSAR run")
    task_type: str = Field(default="auto", description="auto, regression, or classification")
    rows: List[QSARTrainingRow] = Field(..., description="Training rows parsed from uploaded CSV")
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    metric: str = Field(default="SPEARMANR", description="Validation metric, e.g. SPEARMANR, RMSE, AUC, ACC")
    partition_method: str = Field(default="skeleton", description="Dataset partition method. Currently skeleton scaffold split is used.")
    epochs: int = Field(default=120, ge=10, le=2000)
    random_seed: int = Field(default=1207)


class QSARTrainResponse(BaseModel):
    """Response for user-uploaded QSAR model training."""
    status: str
    job_id: Opt[str] = None
    model_name: str
    task_type: str
    n_total: int
    n_valid: int
    n_invalid: int
    train_size: int = 0
    test_size: int = 0
    metrics: Dict[str, float] = Field(default_factory=dict)
    predictions: List[Dict[str, Any]] = Field(default_factory=list)
    invalid_rows: List[Dict[str, Any]] = Field(default_factory=list)
    download_url: Opt[str] = None
    expires_at: Opt[str] = None
    user_model_id: Opt[str] = None
    error: Opt[str] = None


class UserModelInfo(BaseModel):
    id: str
    name: str
    model_type: str
    task_type: str
    ouroboros_model: str
    predictor_name: str
    metric: Opt[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    train_size: int = 0
    valid_size: int = 0
    test_size: int = 0
    n_valid: int = 0
    n_invalid: int = 0
    created_at: str
    updated_at: str
    job_id: Opt[str] = None
    description: str = ""
    manifest: Dict[str, Any] = Field(default_factory=dict)
    size_bytes: int = 0
    version: int = 1


class UserModelsResponse(BaseModel):
    models: List[UserModelInfo] = Field(default_factory=list)


class UserModelPredictRequest(BaseModel):
    smiles_list: List[str] = Field(..., min_items=1, max_items=5000)


class UserModelPrediction(BaseModel):
    smiles: str
    canonical_smiles: Opt[str] = None
    valid: bool
    prediction: Opt[float] = None
    probability: Opt[float] = None
    error: Opt[str] = None


class UserModelPredictResponse(BaseModel):
    status: str
    job_id: Opt[str] = None
    model_id: str
    model_name: str
    task_type: str
    predictions: List[UserModelPrediction] = Field(default_factory=list)
    download_url: Opt[str] = None
    expires_at: Opt[str] = None
    error: Opt[str] = None


def _model_payload(model: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": model["id"],
        "name": model["name"],
        "model_type": model.get("model_type", "qsar"),
        "task_type": model.get("task_type", "regression"),
        "ouroboros_model": model.get("ouroboros_model", "Ouroboros_M1c"),
        "predictor_name": model.get("predictor_name", ""),
        "metric": model.get("metric"),
        "metrics": model.get("metrics") or {},
        "train_size": int(model.get("train_size") or 0),
        "valid_size": int(model.get("valid_size") or 0),
        "test_size": int(model.get("test_size") or 0),
        "n_valid": int(model.get("n_valid") or 0),
        "n_invalid": int(model.get("n_invalid") or 0),
        "created_at": model.get("created_at"),
        "updated_at": model.get("updated_at"),
        "job_id": model.get("job_id"),
        "description": model.get("description") or "",
        "manifest": model.get("manifest") or {},
        "size_bytes": int(model.get("size_bytes") or 0),
        "version": int(model.get("version") or 1),

    }


def _response_payload(response: BaseModel) -> dict:
    if hasattr(response, "model_dump"):
        return response.model_dump()
    return response.dict()


@router.get("/available-predictors", response_model=AvailablePredictorsResponse)
async def get_available_predictors(model_name: str = "Ouroboros_M1c"):
    """Get list of available property predictors with descriptions."""
    import json
    
    try:
        config = get_config()
        model_path = config.get_model_path(model_name)
        
        # Predictor descriptions mapping
        predictor_descriptions = {
            "Caco2": "Caco-2 cell permeability (intestinal absorption)",
            "Solubility": "Aqueous solubility prediction",
            "Lipophilicity": "LogP/LogD lipophilicity prediction",
            "SA": "Synthetic accessibility score",
            "HLM": "Human liver microsomal stability",
            "hERG": "hERG channel inhibition risk",
            "BBB": "Blood-brain barrier penetration",
            "CYP3A4": "CYP3A4 inhibition",
            "CYP2D6": "CYP2D6 inhibition",
        }
        
        # Find available predictors
        predictors = []
        for item in model_path.iterdir():
            if item.is_dir():
                # Check if it has the required files
                if (item / "Decoder.pt").exists() or (item / "Projector.pt").exists():
                    # Try to load predictor config
                    predictor_json = item / "predictor.json"
                    task_type = "regression"
                    if predictor_json.exists():
                        try:
                            with open(predictor_json, 'r') as f:
                                pred_config = json.load(f)
                                task_type = pred_config.get('task', 'regression')
                        except:
                            pass
                    
                    predictors.append(PredictorInfo(
                        name=item.name,
                        description=predictor_descriptions.get(item.name, f"{item.name} property prediction"),
                        task_type=task_type
                    ))
        
        return AvailablePredictorsResponse(
            predictors=predictors,
            model_name=model_name
        )
    except Exception as e:
        return AvailablePredictorsResponse(
            predictors=[],
            model_name=model_name
        )


@router.get("/available-properties")
async def get_available_properties(model_name: str = "Ouroboros_M1c"):
    """Get list of available property predictors."""
    try:
        config = get_config()
        model_path = config.get_model_path(model_name)
        
        # Find available predictors
        available = []
        for item in model_path.iterdir():
            if item.is_dir() and (item / "Decoder.pt").exists():
                available.append(item.name)
        
        return {"properties": available, "model": model_name}
    except Exception as e:
        return {"properties": [], "error": str(e)}


@router.get("/user-models", response_model=UserModelsResponse)
async def get_user_models(user: dict = Depends(get_current_user)):
    """List reusable models owned by the current user."""
    models = list_user_models(user["id"])
    return UserModelsResponse(models=[UserModelInfo(**_model_payload(model)) for model in models])


@router.get("/user-models/usage")
async def get_user_model_usage(user: dict = Depends(get_current_user)):
    used = user_model_usage(user["id"])
    quota = int(float(__import__("os").getenv("DRUGMINER_USER_MODEL_QUOTA_GB", "10")) * 1024 ** 3)
    return {"used_bytes": used, "quota_bytes": quota, "remaining_bytes": max(0, quota - used)}


@router.get("/user-models/{model_id}", response_model=UserModelInfo)

async def get_user_model_detail(model_id: str, user: dict = Depends(get_current_user)):
    """Get a reusable user model."""
    model = get_user_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    ensure_owner_or_admin(model.get("user_id"), user)
    return UserModelInfo(**_model_payload(model))


@router.delete("/user-models/{model_id}")
async def delete_user_model(model_id: str, user: dict = Depends(get_current_user)):
    """Hide a reusable user model from the user's model library."""
    model = get_user_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    ensure_owner_or_admin(model.get("user_id"), user)
    if not soft_delete_user_model(model_id):
        raise HTTPException(status_code=404, detail="Model not found")
    record_audit_event(
        actor_user_id=user.get("id"),
        action="model.delete",
        resource_type="user_model",
        resource_id=model_id,
        target_user_id=model.get("user_id"),
        metadata={"name": model.get("name"), "size_bytes": model.get("size_bytes")},
    )
    return {"message": "Model deleted"}


@router.post("/user-models/{model_id}/predict", response_model=UserModelPredictResponse)
async def predict_with_user_model(model_id: str, request: UserModelPredictRequest, user: dict = Depends(get_current_user)):
    """Predict molecules with one of the current user's trained QSAR models."""
    model = get_user_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    ensure_owner_or_admin(model.get("user_id"), user)

    job = job_manager.create_job(
        job_type=JobType.PROPERTY_PREDICTION.value,
        user_id=user.get("id"),
        queue_name="standard",
        details={
            "name": f"User QSAR Prediction: {model.get('name')}",
            "description": f"Predicting {len(request.smiles_list)} molecules with user QSAR model",
            "user_model_id": model_id,
            "model_name": model.get("name"),
            "num_molecules": len(request.smiles_list),
        },
    )
    job_manager.start_job(job.id, worker_id="api")

    def _predict_user_model_sync():
        try:
            import pandas as pd
            from pathlib import Path
            from rdkit import Chem
            from model.QSAR import QSAR

            model_dir = Path(model["model_dir"])
            predictor_name = model["predictor_name"]
            if not model_dir.exists() or not (model_dir / predictor_name).exists():
                raise FileNotFoundError(f"Registered model files not found: {model_dir / predictor_name}")

            valid_items = []
            prediction_rows = []
            for idx, smiles in enumerate(request.smiles_list, start=1):
                raw = (smiles or "").strip()
                mol = Chem.MolFromSmiles(raw) if raw else None
                if mol is None:
                    prediction_rows.append(UserModelPrediction(smiles=raw, valid=False, error="Invalid SMILES"))
                    continue
                canonical = Chem.MolToSmiles(mol)
                valid_items.append({"input": raw, "canonical": canonical})

            if valid_items:
                df = pd.DataFrame({"SMILES": [item["canonical"] for item in valid_items]})
                loaded_model = QSAR(model_name=str(model_dir), predictor_name=predictor_name, batch_size=48)
                pred_df = loaded_model.predict_score(df, as_pandas=True)
                pred_col = pred_df.columns[0]
                metrics = model.get("metrics") or {}
                normalization = metrics.get("normalization") if isinstance(metrics, dict) else None
                task_type = model.get("task_type") or "regression"
                for idx, item in enumerate(valid_items):
                    pred_value = float(pred_df.iloc[idx][pred_col])
                    probability = None
                    prediction = pred_value
                    if task_type == "classification":
                        probability = pred_value
                        prediction = 1.0 if pred_value >= 0.5 else 0.0
                    elif isinstance(normalization, dict):
                        min_value = float(normalization.get("min_value", 0.0))
                        max_value = float(normalization.get("max_value", 1.0))
                        prediction = pred_value * (max_value - min_value) + min_value
                    prediction_rows.append(UserModelPrediction(
                        smiles=item["input"],
                        canonical_smiles=item["canonical"],
                        valid=True,
                        prediction=prediction,
                        probability=probability,
                    ))

            csv_rows = []
            for item in prediction_rows:
                row = item.dict() if hasattr(item, "dict") else item.model_dump()
                csv_rows.append(row)
            stored_result = result_storage.store_result(
                job_id=job.id,
                content=pd.DataFrame(csv_rows).to_csv(index=False),
                filename=f"user_qsar_prediction_{job.id}.csv",
                content_type="text/csv",
                user_id=user.get("id"),
            )
            response = UserModelPredictResponse(
                status="success",
                job_id=job.id,
                model_id=model_id,
                model_name=model.get("name"),
                task_type=model.get("task_type") or "regression",
                predictions=prediction_rows,
                download_url=result_storage.get_download_url(stored_result.id),
                expires_at=stored_result.expires_at,
            )
            job_manager.complete_job(
                job.id,
                result={**_response_payload(response), "summary": f"Predicted {len(prediction_rows)} molecules with user QSAR model"},
            )
            return response
        except Exception as e:
            import traceback
            logger.exception("User QSAR prediction failed")
            job_manager.fail_job(job.id, str(e))
            return UserModelPredictResponse(
                status="error",
                job_id=job.id,
                model_id=model_id,
                model_name=model.get("name"),
                task_type=model.get("task_type") or "regression",
                error=f"{str(e)}\n{traceback.format_exc()}",
            )

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, _predict_user_model_sync)




@router.post(
    "/qsar-train",
    response_model=QSARTrainResponse,
    summary="Queue Ouroboros M1c QSAR Model Training",
    description="Validate uploaded rows and queue reproducible Ouroboros M1c QSAR training.",
)
async def train_uploaded_qsar(request: QSARTrainRequest, user: dict = Depends(get_current_user)):
    return queue_user_qsar(request, user)


def queue_user_qsar(request: QSARTrainRequest, user: dict, *, activity_dataset: Opt[dict] = None):
    if len(request.rows) < 30:
        raise HTTPException(status_code=400, detail="At least 30 rows are required for Ouroboros QSAR training")
    if len(request.rows) > 10000:
        raise HTTPException(status_code=400, detail="At most 10000 rows are supported per QSAR training run")
    requested_task = (request.task_type or "auto").lower().strip()
    if requested_task not in {"auto", "regression", "classification"}:
        raise HTTPException(status_code=400, detail="task_type must be auto, regression, or classification")
    if (request.partition_method or "skeleton").lower().strip() != "skeleton":
        raise HTTPException(status_code=400, detail="Only skeleton scaffold partitioning is currently supported")
    metric = (request.metric or "SPEARMANR").upper().strip()
    valid_metrics = {"SPEARMANR", "RMSE", "MAE", "PEARSONR", "AUC", "AUROC", "ACC"}
    if metric not in valid_metrics:
        raise HTTPException(status_code=400, detail="Unsupported metric: %s" % metric)
    if metric == "AUC":
        metric = "AUROC"

    clean_name = (request.model_name or "UserQSAR").strip()[:80] or "UserQSAR"
    timeout_seconds = max(3600, min(86400, int(request.epochs) * 120))
    job = job_manager.create_job(
        job_type=JobType.MODEL_TRAINING.value,
        user_id=user.get("id"),
        details={
            "name": "Ouroboros QSAR: %s" % clean_name,
            "description": "Queued user QSAR training on %d rows with Ouroboros_M1c" % len(request.rows),
            "model_name": clean_name,
            "ouroboros_model": "Ouroboros_M1c",
            "task_type": requested_task,
            "num_rows": len(request.rows),
            "partition_method": "skeleton",
            "metric": metric,
            "epochs": request.epochs,
        },
        queue_name="gpu",
        max_retries=1,
        timeout_seconds=timeout_seconds,
    )
    user_model_id = create_uuid()
    rows = []
    for row in request.rows:
        rows.append(row.model_dump() if hasattr(row, "model_dump") else row.dict())
    payload = {
        "user_id": user.get("id"),
        "user_model_id": user_model_id,
        "model_name": clean_name,
        "task_type": requested_task,
        "metric": metric,
        "epochs": int(request.epochs),
        "random_seed": int(request.random_seed),
        "rows": rows,
    }
    if activity_dataset:
        payload["activity_dataset"] = activity_dataset
    try:
        from ouroboros_agent.core.task_queue import task_queue
        task_queue.enqueue(
            job.id,
            "qsar.train",
            payload,
            queue_name="gpu",
            timeout_seconds=timeout_seconds,
            max_retries=1,
        )
    except Exception as exc:
        job_manager.fail_job(job.id, "Queue submission failed: %s" % exc)
        raise HTTPException(status_code=503, detail=str(exc))
    return QSARTrainResponse(
        status="queued",
        job_id=job.id,
        model_name=clean_name,
        task_type=requested_task,
        n_total=len(request.rows),
        n_valid=0,
        n_invalid=0,
    )

@router.post(
    "/predict-smiles",
    response_model=SimplePredictResponse,
    summary="Predict Properties from SMILES",
    description="""
    Predict molecular properties directly from SMILES strings.
    
    This simplified endpoint accepts a list of SMILES and a predictor name,
    returning predictions for each molecule.
    
    Available predictors can be found using the /available-predictors endpoint.
    """
)
async def predict_smiles(request: SimplePredictRequest):
    """Predict properties from SMILES (non-blocking)."""
    import json
    
    # Create job for tracking
    job = job_manager.create_job(
        job_type=JobType.PROPERTY_PREDICTION.value,
        details={
            "name": f"Property Prediction: {request.predictor_name}",
            "description": f"Predicting {request.predictor_name} for {len(request.smiles_list)} molecules",
            "predictor_name": request.predictor_name,
            "num_molecules": len(request.smiles_list)
        }
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)
    
    def _predict_smiles_sync():
        """Synchronous predict SMILES logic."""
        try:
            import tempfile
            import pandas as pd
            from pathlib import Path
            from rdkit import Chem
            
            config = get_config()
            model_path = config.get_model_path(request.model_name)
            
            # Check if predictor exists
            predictor_path = model_path / request.predictor_name
            if not predictor_path.exists():
                job_manager.fail_job(job.id, f"Predictor '{request.predictor_name}' not found")
                return SimplePredictResponse(
                    status="error",
                    predictor_name=request.predictor_name,
                    error=f"Predictor '{request.predictor_name}' not found. Run /available-predictors to see available options."
                )
            
            # Get task type from predictor config
            task_type = "regression"
            predictor_json = predictor_path / "predictor.json"
            if predictor_json.exists():
                try:
                    with open(predictor_json, 'r') as f:
                        pred_config = json.load(f)
                        task_type = pred_config.get('task', 'regression')
                except:
                    pass
            
            # Find available predictors for info
            available_predictors = []
            for item in model_path.iterdir():
                if item.is_dir() and ((item / "Decoder.pt").exists() or (item / "Projector.pt").exists()):
                    available_predictors.append(item.name)
            
            # Validate SMILES and create temp file
            valid_smiles = []
            validity_map = {}
            for smi in request.smiles_list:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    canonical = Chem.MolToSmiles(mol)
                    valid_smiles.append(canonical)
                    validity_map[smi] = {"valid": True, "canonical": canonical}
                else:
                    validity_map[smi] = {"valid": False, "canonical": None}
            
            predictions_map = {}
            
            if valid_smiles:
                # Create temp CSV
                with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                    df = pd.DataFrame({'SMILES': valid_smiles})
                    df.to_csv(f.name, index=False)
                    temp_path = f.name
                
                try:
                    # Run predictions
                    result = predict_properties(
                        model_path=str(model_path),
                        dataset_path=temp_path,
                        smiles_column='SMILES',
                        properties=[request.predictor_name]
                    )
                    
                    # Load results
                    results_df = pd.read_csv(result["results_path"])
                    
                    # Map predictions back
                    for idx, row in results_df.iterrows():
                        smi = row['SMILES']
                        pred_col = request.predictor_name.replace('.', '_')
                        if pred_col in row:
                            predictions_map[smi] = float(row[pred_col])
                        elif request.predictor_name in row:
                            predictions_map[smi] = float(row[request.predictor_name])
                    
                    # Cleanup temp files
                    Path(temp_path).unlink(missing_ok=True)
                    Path(result["results_path"]).unlink(missing_ok=True)
                    
                except Exception as e:
                    Path(temp_path).unlink(missing_ok=True)
                    raise e
            
            # Build response
            predictions = []
            for smi in request.smiles_list:
                info = validity_map.get(smi, {"valid": False, "canonical": None})
                if info["valid"]:
                    canonical = info["canonical"]
                    pred_value = predictions_map.get(canonical)
                    predictions.append(MoleculePrediction(
                        smiles=smi,
                        valid=True,
                        prediction=pred_value,
                        predictions={request.predictor_name: pred_value} if pred_value is not None else {}
                    ))
                else:
                    predictions.append(MoleculePrediction(
                        smiles=smi,
                        valid=False,
                        prediction=None,
                        predictions={}
                    ))
            
            # Build response
            response = SimplePredictResponse(
                status="success",
                job_id=job.id,
                predictor_name=request.predictor_name,
                task_type=task_type,
                available_properties=available_predictors,
                predictions=predictions
            )
            
            # Complete job with full results for history retrieval
            job_manager.complete_job(
                job.id, 
                result=response.model_dump(), 
                summary=f"Predicted {request.predictor_name} for {len(predictions)} molecules"
            )
            
            # Send email notification if requested
            if request.notification_email:
                try:
                    from datetime import datetime
                    from ouroboros_agent.core.email_service import email_service
                    
                    current_time = datetime.now().isoformat()
                    
                    # Format results data for CSV
                    results_data = [
                        {
                            'smiles': pred.smiles,
                            'prediction': f'{pred.prediction:.4f}' if pred.valid and pred.prediction is not None else 'N/A',
                            'valid': 'Yes' if pred.valid else 'No'
                        }
                        for pred in predictions
                    ]
                    
                    summary = f"Predictor: {request.predictor_name}\nTask Type: {task_type}\nTotal Molecules: {len(request.smiles_list)}\nValid Predictions: {sum(1 for p in predictions if p.valid)}"
                    
                    email_service.send_job_notification(
                        recipient=request.notification_email,
                        job_id=job.id,
                        job_type="Property Prediction",
                        status="COMPLETED",
                        start_time=current_time,
                        end_time=current_time,
                        results_data=results_data,
                        results_filename="property_prediction_results.csv",
                        summary=summary
                    )
                    logger.info(f"📧 Email notification sent to {request.notification_email}")
                except Exception as email_error:
                    logger.warning(f"⚠️ Failed to send email notification: {email_error}")
            
            return response
            
        except Exception as e:
            import traceback
            job_manager.fail_job(job.id, str(e))
            return SimplePredictResponse(
                status="error",
                predictor_name=request.predictor_name,
                error=f"{str(e)}\n{traceback.format_exc()}"
            )
    
    # Run sync function in thread pool
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_thread_pool, _predict_smiles_sync)
    return result
