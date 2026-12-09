"""
Pydantic schemas for API requests and responses.
"""

from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from enum import Enum


# ============================================================================
# Common Schemas
# ============================================================================

class StatusEnum(str, Enum):
    """Status of API response."""
    success = "success"
    error = "error"
    pending = "pending"


class BaseResponse(BaseModel):
    """Base response model."""
    status: StatusEnum = StatusEnum.success
    message: Optional[str] = None


class ErrorResponse(BaseModel):
    """Error response model."""
    status: StatusEnum = StatusEnum.error
    error: str
    detail: Optional[str] = None


# ============================================================================
# Screening Schemas
# ============================================================================

class ScreeningRequest(BaseModel):
    """Request for virtual screening."""
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of the Ouroboros model to use"
    )
    compound_library_path: str = Field(
        ...,
        description="Path to compound library CSV file"
    )
    profile_path: str = Field(
        ...,
        description="Path to pharmacological profile CSV file"
    )
    job_name: str = Field(
        default="virtual_screening",
        description="Name for this screening job"
    )
    smiles_column: str = Field(
        default="SMILES",
        description="Name of SMILES column"
    )
    label_column: str = Field(
        default="Target",
        description="Name of label/weight column in profile"
    )
    probe_cluster: bool = Field(
        default=True,
        description="Whether to cluster probes with same target"
    )
    flooding: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Similarity flooding threshold"
    )
    keep_top: int = Field(
        default=1000,
        ge=1,
        description="Number of top compounds to keep"
    )


class ScreeningResponse(BaseResponse):
    """Response for virtual screening."""
    results_path: Optional[str] = None
    num_compounds: Optional[int] = None
    num_results: Optional[int] = None
    top_scores: Optional[List[float]] = None


class SimilarityRequest(BaseModel):
    """Request for calculating molecular similarity."""
    smiles1: str = Field(
        ...,
        description="First SMILES string"
    )
    smiles2: str = Field(
        ...,
        description="Second SMILES string"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type: morgan, rdkit, maccs, topological"
    )
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of the Ouroboros model to use (for deep learning similarity)"
    )
    use_ouroboros: bool = Field(
        default=False,
        description="Use Ouroboros embeddings instead of fingerprints"
    )
    metric: str = Field(
        default="Cosine",
        description="Metric for Ouroboros: Cosine, Pearson, Euclidean, Manhattan"
    )


class SimilarityResponse(BaseResponse):
    """Response for molecular similarity."""
    smiles1: Optional[str] = None
    smiles2: Optional[str] = None
    similarity: Optional[float] = None
    metric: Optional[str] = None
    fingerprint: Optional[str] = None


class BatchSimilarityRequest(BaseModel):
    """Request for batch similarity calculation."""
    query_smiles: str = Field(
        ...,
        description="Query molecule SMILES"
    )
    target_smiles_list: List[str] = Field(
        ...,
        description="List of target SMILES to compare against"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type"
    )
    top_k: int = Field(
        default=10,
        ge=1,
        description="Number of top results to return"
    )


class BatchSimilarityResponse(BaseResponse):
    """Response for batch similarity calculation."""
    query_smiles: Optional[str] = None
    total_targets: Optional[int] = None
    valid_targets: Optional[int] = None
    invalid_targets: Optional[int] = None
    top_matches: Optional[List[Dict[str, Any]]] = None
    fingerprint: Optional[str] = None
    metric: Optional[str] = None


class SimilarityMatrixRequest(BaseModel):
    """Request for similarity matrix calculation."""
    smiles_list: List[str] = Field(
        ...,
        min_length=2,
        description="List of SMILES for pairwise comparison"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type"
    )


class SimilarityMatrixResponse(BaseResponse):
    """Response for similarity matrix calculation."""
    smiles: Optional[List[str]] = None
    num_molecules: Optional[int] = None
    invalid_count: Optional[int] = None
    matrix: Optional[List[List[float]]] = None
    statistics: Optional[Dict[str, float]] = None
    fingerprint: Optional[str] = None
    metric: Optional[str] = None


class DiversityRequest(BaseModel):
    """Request for diversity analysis."""
    smiles_list: List[str] = Field(
        ...,
        min_length=2,
        description="List of SMILES to analyze"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type"
    )
    cluster_threshold: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Tanimoto distance threshold for clustering"
    )


class DiversityResponse(BaseResponse):
    """Response for diversity analysis."""
    num_molecules: Optional[int] = None
    invalid_count: Optional[int] = None
    num_clusters: Optional[int] = None
    largest_cluster: Optional[int] = None
    singletons: Optional[int] = None
    avg_cluster_size: Optional[float] = None
    diversity_score: Optional[float] = None
    cluster_threshold: Optional[float] = None
    cluster_assignments: Optional[List[Dict[str, Any]]] = None
    fingerprint: Optional[str] = None

class BatchSimilarityRequest(BaseModel):
    """Request for batch similarity calculation."""
    query_smiles: str = Field(
        ...,
        description="Query molecule SMILES"
    )
    target_smiles_list: List[str] = Field(
        ...,
        description="List of target SMILES strings"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type: morgan, rdkit, maccs, topological"
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Return top K most similar molecules"
    )


class BatchSimilarityResponse(BaseResponse):
    """Response for batch similarity calculation."""
    query_smiles: Optional[str] = None
    total_targets: Optional[int] = None
    valid_targets: Optional[int] = None
    invalid_targets: Optional[int] = None
    top_matches: Optional[List[Dict[str, Any]]] = None
    fingerprint: Optional[str] = None
    metric: Optional[str] = None


class SimilarityMatrixRequest(BaseModel):
    """Request for pairwise similarity matrix."""
    smiles_list: List[str] = Field(
        ...,
        min_length=2,
        description="List of SMILES strings"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type"
    )


class SimilarityMatrixResponse(BaseResponse):
    """Response for similarity matrix."""
    smiles: Optional[List[str]] = None
    num_molecules: Optional[int] = None
    invalid_count: Optional[int] = None
    matrix: Optional[List[List[float]]] = None
    statistics: Optional[Dict[str, float]] = None
    fingerprint: Optional[str] = None
    metric: Optional[str] = None


class DiversityRequest(BaseModel):
    """Request for diversity analysis."""
    smiles_list: List[str] = Field(
        ...,
        min_length=2,
        description="List of SMILES strings"
    )
    fingerprint: str = Field(
        default="morgan",
        description="Fingerprint type"
    )
    cluster_threshold: float = Field(
        default=0.4,
        ge=0.1,
        le=0.9,
        description="Tanimoto threshold for clustering"
    )


class DiversityResponse(BaseResponse):
    """Response for diversity analysis."""
    num_molecules: Optional[int] = None
    invalid_count: Optional[int] = None
    num_clusters: Optional[int] = None
    largest_cluster: Optional[int] = None
    singletons: Optional[int] = None
    avg_cluster_size: Optional[float] = None
    diversity_score: Optional[float] = None
    cluster_threshold: Optional[float] = None
    cluster_assignments: Optional[List[Dict[str, Any]]] = None
    fingerprint: Optional[str] = None


# ============================================================================
# Modeling Schemas
# ============================================================================

class MetricEnum(str, Enum):
    """Validation metrics for property modeling."""
    SPEARMANR = "SPEARMANR"
    RMSE = "RMSE"
    AUC = "AUC"
    ACC = "ACC"
    MAE = "MAE"


class TrainModelRequest(BaseModel):
    """Request for training property model."""
    dataset_prefix: str = Field(
        ...,
        description="Path prefix for dataset files (train/valid/test)"
    )
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of Ouroboros model"
    )
    predictor_name: str = Field(
        ...,
        description="Name for the trained predictor"
    )
    smiles_column: str = Field(
        default="SMILES",
        description="Name of SMILES column"
    )
    label_column: str = Field(
        default="Label",
        description="Name of label column"
    )
    metric: MetricEnum = Field(
        default=MetricEnum.SPEARMANR,
        description="Validation metric"
    )
    batch_size: Optional[int] = Field(
        default=None,
        ge=16,
        le=256,
        description="Training batch size (auto if not set)"
    )
    learning_rate: Optional[float] = Field(
        default=None,
        description="Learning rate (auto if not set)"
    )
    epochs: Optional[int] = Field(
        default=None,
        ge=1,
        description="Number of epochs (auto if not set)"
    )
    patience: int = Field(
        default=60,
        ge=10,
        description="Early stopping patience"
    )


class TrainModelResponse(BaseResponse):
    """Response for training property model."""
    model_path: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    training_info: Optional[Dict[str, Any]] = None


class PredictRequest(BaseModel):
    """Request for property prediction."""
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of Ouroboros model"
    )
    dataset_path: str = Field(
        ...,
        description="Path to dataset CSV file"
    )
    smiles_column: str = Field(
        default="SMILES",
        description="Name of SMILES column"
    )
    properties: Optional[List[str]] = Field(
        default=None,
        description="List of properties to predict (all if not set)"
    )
    output_path: Optional[str] = Field(
        default=None,
        description="Output file path"
    )


class PredictResponse(BaseResponse):
    """Response for property prediction."""
    results_path: Optional[str] = None
    properties_predicted: Optional[List[str]] = None
    num_molecules: Optional[int] = None
    predictions_summary: Optional[Dict[str, Dict[str, float]]] = None


# ============================================================================
# Generation Schemas
# ============================================================================

class ExplorationModeEnum(str, Enum):
    """Exploration modes."""
    check = "check"
    scaffold_hopping = "scaffold_hopping"
    directional_optimization = "directional_optimization"
    directional_scaffold_hopping = "directional_scaffold_hopping"
    harmonic_scaffold_hopping = "harmonic_scaffold_hopping"
    stochastic_propagation = "stochastic_propagation"


class MigrationModeEnum(str, Enum):
    """Migration modes."""
    migration = "migration"
    restricted_migration = "restricted_migration"


class OptimizerEnum(str, Enum):
    """Optimizer types."""
    AdamW = "AdamW"
    MCMC = "MCMC"


class CheckMoleculeRequest(BaseModel):
    """Request for molecule reconstruction check."""
    smiles: str = Field(
        ...,
        description="SMILES string to check"
    )
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of Ouroboros model"
    )
    job_name: str = Field(
        default="check",
        description="Job name"
    )


class CheckMoleculeResponse(BaseResponse):
    """Response for molecule reconstruction check."""
    original_smiles: Optional[str] = None
    results_path: Optional[str] = None
    reconstructed: Optional[List[str]] = None
    similarities: Optional[List[float]] = None
    best_similarity: Optional[float] = None
    recommendation: Optional[str] = None


class ExplorationRequest(BaseModel):
    """Request for chemical exploration."""
    start_smiles: str = Field(
        ...,
        description="Starting molecule SMILES"
    )
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of Ouroboros model"
    )
    job_name: str = Field(
        default="exploration",
        description="Job name"
    )
    mode: ExplorationModeEnum = Field(
        default=ExplorationModeEnum.scaffold_hopping,
        description="Exploration mode"
    )
    navigator_properties: Optional[List[str]] = Field(
        default=None,
        description="Properties to optimize (for directional modes)"
    )
    optimizer: OptimizerEnum = Field(
        default=OptimizerEnum.AdamW,
        description="Optimizer type"
    )
    replica_num: int = Field(
        default=10,
        ge=1,
        le=600,
        description="Number of replicas"
    )
    steps: int = Field(
        default=600,
        ge=100,
        le=2000,
        description="Optimization steps"
    )
    step_interval: int = Field(
        default=10,
        ge=1,
        description="Save interval"
    )
    loud: float = Field(
        default=0.4,
        ge=0.05,
        le=0.8,
        description="Noise level"
    )
    temperature: float = Field(
        default=0.6,
        ge=0.1,
        le=1.0,
        description="Sampling temperature"
    )
    learning_rate: float = Field(
        default=3.0e-5,
        description="Learning rate"
    )


class ExplorationResponse(BaseResponse):
    """Response for chemical exploration."""
    job_id: Optional[str] = None
    results_path: Optional[str] = None
    num_generated: Optional[int] = None
    unique_molecules: Optional[int] = None
    top_similarities: Optional[List[float]] = None
    properties_optimized: Optional[List[str]] = None


class MigrationRequest(BaseModel):
    """Request for chemical migration."""
    ref_smiles: str = Field(
        ...,
        description="Reference/target molecule SMILES"
    )
    start_smiles: Optional[str] = Field(
        default=None,
        description="Starting molecule SMILES (optional)"
    )
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of Ouroboros model"
    )
    job_name: str = Field(
        default="migration",
        description="Job name"
    )
    mode: MigrationModeEnum = Field(
        default=MigrationModeEnum.migration,
        description="Migration mode"
    )
    navigator_properties: Optional[List[str]] = Field(
        default=None,
        description="Properties for restricted migration"
    )
    mol4seed: bool = Field(
        default=True,
        description="Use molecule as seed"
    )
    optimizer: OptimizerEnum = Field(
        default=OptimizerEnum.AdamW,
        description="Optimizer type"
    )
    replica_num: int = Field(
        default=10,
        ge=1,
        le=600,
        description="Number of replicas"
    )
    steps: int = Field(
        default=600,
        ge=100,
        le=2000,
        description="Optimization steps"
    )
    step_interval: int = Field(
        default=10,
        ge=1,
        description="Save interval"
    )
    loud: float = Field(
        default=0.4,
        ge=0.05,
        le=0.8,
        description="Noise level"
    )
    temperature: float = Field(
        default=0.6,
        ge=0.1,
        le=1.0,
        description="Sampling temperature"
    )
    learning_rate: float = Field(
        default=1.0e-5,
        description="Learning rate"
    )


class MigrationResponse(BaseResponse):
    """Response for chemical migration."""
    job_id: Optional[str] = None
    results_path: Optional[str] = None
    num_generated: Optional[int] = None
    trajectory_similarities: Optional[List[float]] = None
    final_similarity: Optional[float] = None


class FusionRequest(BaseModel):
    """Request for chemical fusion."""
    probe_dataset_path: str = Field(
        ...,
        description="Path to probe dataset CSV"
    )
    fusion_targets: List[str] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Two target names to fuse"
    )
    model_name: str = Field(
        default="Ouroboros_M1c",
        description="Name of Ouroboros model"
    )
    job_name: str = Field(
        default="fusion",
        description="Job name"
    )
    smiles_column: str = Field(
        default="SMILES",
        description="SMILES column name"
    )
    target_column: str = Field(
        default="Target",
        description="Target column name"
    )
    id_column: str = Field(
        default="ID",
        description="ID column name"
    )
    predictor_constraints: Optional[Dict[str, float]] = Field(
        default=None,
        description="Property constraints {name: target_value}"
    )
    fusion_temperature: float = Field(
        default=0.6,
        ge=0.1,
        le=1.0,
        description="Fusion sampling temperature"
    )
    optimizer: OptimizerEnum = Field(
        default=OptimizerEnum.AdamW,
        description="Optimizer type"
    )
    replica_num: int = Field(
        default=10,
        ge=1,
        le=600,
        description="Number of replicas"
    )
    steps: int = Field(
        default=600,
        ge=100,
        le=2000,
        description="Optimization steps"
    )


class FusionResponse(BaseResponse):
    """Response for chemical fusion."""
    results_path: Optional[str] = None
    matrix_path: Optional[str] = None
    num_generated: Optional[int] = None
    target_1: Optional[str] = None
    target_2: Optional[str] = None
    target_1_molecules: Optional[int] = None
    target_2_molecules: Optional[int] = None
    top_scores: Optional[List[float]] = None


# ============================================================================
# Utility Schemas
# ============================================================================

class ValidateSmilesRequest(BaseModel):
    """Request for SMILES validation."""
    smiles: Union[str, List[str]] = Field(
        ...,
        description="SMILES string or list of SMILES"
    )


class ValidateSmilesResponse(BaseResponse):
    """Response for SMILES validation."""
    # For single SMILES
    valid: Optional[bool] = None
    canonical_smiles: Optional[str] = None
    mol_weight: Optional[float] = None
    num_atoms: Optional[int] = None
    error: Optional[str] = None
    
    # For batch validation
    valid_count: Optional[int] = None
    invalid_count: Optional[int] = None
    results: Optional[List[Dict[str, Any]]] = None


class PartitionDatasetRequest(BaseModel):
    """Request for dataset partitioning."""
    dataset_path: str = Field(
        ...,
        description="Path to dataset CSV"
    )
    output_prefix: str = Field(
        ...,
        description="Output filename prefix"
    )
    smiles_column: str = Field(
        default="SMILES",
        description="SMILES column name"
    )
    label_column: str = Field(
        default="Label",
        description="Label column name"
    )
    test_ratio: float = Field(
        default=0.3,
        ge=0.1,
        le=0.5,
        description="Test set ratio"
    )
    valid_ratio: float = Field(
        default=0.1,
        ge=0.05,
        le=0.3,
        description="Validation set ratio"
    )
    method: str = Field(
        default="skeleton",
        description="Split method: skeleton, CombineFP, MACCS, ECFP4, etc."
    )
    output_dir: Optional[str] = Field(
        default=None,
        description="Output directory"
    )


class PartitionDatasetResponse(BaseResponse):
    """Response for dataset partitioning."""
    train_path: Optional[str] = None
    valid_path: Optional[str] = None
    test_path: Optional[str] = None
    train_size: Optional[int] = None
    valid_size: Optional[int] = None
    test_size: Optional[int] = None
    method: Optional[str] = None


# ============================================================================
# Boltz2 Affinity Prediction Schemas
# ============================================================================

class AffinityPredictionRequest(BaseModel):
    """Request for Boltz2 affinity prediction."""
    protein_sequence: str = Field(
        ...,
        description="Protein amino acid sequence"
    )
    ligand_smiles: str = Field(
        ...,
        description="Ligand SMILES string"
    )
    use_msa_server: bool = Field(
        default=True,
        description="Use MSA server for sequence alignment"
    )
    recycling_steps: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of recycling steps"
    )
    diffusion_samples: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of structure diffusion samples"
    )
    diffusion_samples_affinity: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of diffusion samples for affinity"
    )
    device: str = Field(
        default="gpu",
        description="Device to use: gpu or cpu"
    )


class AffinityPredictionResponse(BaseResponse):
    """Response for Boltz2 affinity prediction."""
    smiles: Optional[str] = None
    affinity_pred_value: Optional[float] = None  # log10(IC50) in μM
    affinity_probability_binary: Optional[float] = None  # 0-1 binder probability
    pIC50_kcal_mol: Optional[float] = None  # Converted to kcal/mol
    confidence_score: Optional[float] = None
    interpretation: Optional[str] = None


class BatchAffinityRequest(BaseModel):
    """Request for batch Boltz2 affinity prediction."""
    protein_sequence: str = Field(
        ...,
        description="Protein amino acid sequence"
    )
    ligand_smiles_list: List[str] = Field(
        ...,
        description="List of ligand SMILES strings"
    )
    use_msa_server: bool = Field(
        default=True,
        description="Use MSA server for sequence alignment"
    )
    recycling_steps: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of recycling steps"
    )
    diffusion_samples_affinity: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of diffusion samples for affinity"
    )
    device: str = Field(
        default="gpu",
        description="Device to use: gpu or cpu"
    )
    top_k: int = Field(
        default=10,
        ge=1,
        description="Number of top results to return"
    )
    notification_email: Optional[str] = Field(
        default=None,
        description="Email address to send results notification"
    )
    protein_name: Optional[str] = Field(
        default=None,
        description="Optional protein name for email context"
    )


class AffinityResultItem(BaseModel):
    """Single affinity result item."""
    rank: int
    smiles: str
    affinity_pred_value: float
    affinity_probability_binary: float
    pIC50_kcal_mol: Optional[float] = None
    confidence_score: Optional[float] = None
    error: Optional[str] = None


class BatchAffinityResponse(BaseResponse):
    """Response for batch Boltz2 affinity prediction."""
    job_id: Optional[str] = None
    protein_sequence: Optional[str] = None
    total_ligands: Optional[int] = None
    successful: Optional[int] = None
    failed: Optional[int] = None
    results: Optional[List[AffinityResultItem]] = None
    sort_by: Optional[str] = None


class Boltz2StatusResponse(BaseModel):
    """Response for Boltz2 installation status."""
    installed: bool
    version: Optional[str] = None
    path: Optional[str] = None
    cuda_available: bool = False
    error: Optional[str] = None


# ============================================================================
# Health Check
# ============================================================================

class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    version: str
    gpu_available: bool
    models_available: List[str]
    boltz2_available: bool = False
