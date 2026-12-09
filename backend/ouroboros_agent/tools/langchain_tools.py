"""
LangChain Tool wrappers for Ouroboros functions.

These tools can be used with LangChain agents for automated
drug discovery workflows.
"""

import json
from typing import Optional, List, Dict, Any, Type, Union
from pydantic import BaseModel, Field

try:
    from langchain_core.tools import BaseTool
    from langchain_core.callbacks import CallbackManagerForToolRun
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    # Create dummy classes for when LangChain is not installed
    class BaseTool:
        pass
    class CallbackManagerForToolRun:
        pass

from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles, partition_dataset
from ouroboros_agent.core.screening import pharm_profiler_screening
from ouroboros_agent.core.modeling import train_property_model, predict_properties
from ouroboros_agent.core.generation import (
    check_molecule_reconstruction,
    chemical_exploration,
    chemical_migration,
    chemical_fusion
)
from ouroboros_agent.config import get_config


# =============================================================================
# Input Schemas
# =============================================================================

class ValidateSmilesInput(BaseModel):
    """Input for validate_smiles tool."""
    smiles: str = Field(description="SMILES string to validate")


class BatchValidateSmilesInput(BaseModel):
    """Input for batch_validate_smiles tool."""
    smiles_list: List[str] = Field(description="List of SMILES strings to validate")


class PartitionDatasetInput(BaseModel):
    """Input for partition_dataset tool."""
    dataset_path: str = Field(description="Path to dataset CSV file")
    output_prefix: str = Field(description="Output filename prefix")
    smiles_column: str = Field(default="SMILES", description="SMILES column name")
    label_column: str = Field(default="Label", description="Label column name")
    test_ratio: float = Field(default=0.3, description="Test set ratio")
    valid_ratio: float = Field(default=0.1, description="Validation set ratio")
    method: str = Field(default="skeleton", description="Splitting method")


class PharmProfilerInput(BaseModel):
    """Input for pharm_profiler_screening tool."""
    compound_library_path: str = Field(description="Path to compound library CSV")
    profile_path: str = Field(description="Path to profile CSV")
    job_name: str = Field(default="virtual_screening", description="Job name")
    model_name: str = Field(default="Ouroboros_M1c", description="Model name")
    smiles_column: str = Field(default="SMILES", description="SMILES column")
    label_column: str = Field(default="Target", description="Label column")
    probe_cluster: bool = Field(default=True, description="Cluster probes")
    flooding: float = Field(default=0.5, description="Similarity threshold")
    keep_top: int = Field(default=1000, description="Top results to keep")


class PredictPropertiesInput(BaseModel):
    """Input for predict_properties tool."""
    dataset_path: str = Field(description="Path to dataset CSV")
    model_name: str = Field(default="Ouroboros_M1c", description="Model name")
    smiles_column: str = Field(default="SMILES", description="SMILES column")
    properties: Optional[List[str]] = Field(default=None, description="Properties to predict")


class ChemicalExplorationInput(BaseModel):
    """Input for chemical_exploration tool."""
    start_smiles: str = Field(description="Starting molecule SMILES")
    job_name: str = Field(default="exploration", description="Job name")
    model_name: str = Field(default="Ouroboros_M1c", description="Model name")
    mode: str = Field(default="scaffold_hopping", description="Exploration mode")
    navigator_properties: Optional[List[str]] = Field(default=None, description="Properties to optimize")
    replica_num: int = Field(default=10, description="Number of replicas")
    steps: int = Field(default=600, description="Optimization steps")
    temperature: float = Field(default=0.6, description="Sampling temperature")


class ChemicalMigrationInput(BaseModel):
    """Input for chemical_migration tool."""
    ref_smiles: str = Field(description="Reference molecule SMILES")
    start_smiles: Optional[str] = Field(default=None, description="Starting molecule SMILES")
    job_name: str = Field(default="migration", description="Job name")
    model_name: str = Field(default="Ouroboros_M1c", description="Model name")
    mode: str = Field(default="migration", description="Migration mode")
    navigator_properties: Optional[List[str]] = Field(default=None, description="Properties to maintain")
    replica_num: int = Field(default=10, description="Number of replicas")
    steps: int = Field(default=600, description="Migration steps")


class ChemicalFusionInput(BaseModel):
    """Input for chemical_fusion tool."""
    probe_dataset_path: str = Field(description="Path to probe dataset CSV")
    fusion_targets: List[str] = Field(description="Two target names to fuse")
    job_name: str = Field(default="fusion", description="Job name")
    model_name: str = Field(default="Ouroboros_M1c", description="Model name")
    smiles_column: str = Field(default="SMILES", description="SMILES column")
    target_column: str = Field(default="Target", description="Target column")
    fusion_temperature: float = Field(default=0.6, description="Fusion temperature")


# =============================================================================
# LangChain Tools
# =============================================================================

if LANGCHAIN_AVAILABLE:
    
    class ValidateSmilesTool(BaseTool):
        """Tool for validating SMILES strings."""
        
        name: str = "validate_smiles"
        description: str = """Validate a SMILES string and get molecular information.
        Returns validity status, canonical SMILES, molecular weight, and atom count.
        Use this to check if a molecule representation is valid."""
        args_schema: Type[BaseModel] = ValidateSmilesInput
        
        def _run(
            self,
            smiles: str,
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            result = validate_smiles(smiles)
            return json.dumps(result, indent=2)
    
    
    class BatchValidateSmilesTool(BaseTool):
        """Tool for batch validating SMILES strings."""
        
        name: str = "batch_validate_smiles"
        description: str = """Validate multiple SMILES strings at once.
        Returns validity status for each molecule."""
        args_schema: Type[BaseModel] = BatchValidateSmilesInput
        
        def _run(
            self,
            smiles_list: List[str],
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            result = batch_validate_smiles(smiles_list)
            return json.dumps(result, indent=2)
    
    
    class PartitionDatasetTool(BaseTool):
        """Tool for partitioning molecular datasets."""
        
        name: str = "partition_dataset"
        description: str = """Split a molecular dataset into train/validation/test sets.
        Uses scaffold-based or fingerprint clustering methods to ensure proper evaluation."""
        args_schema: Type[BaseModel] = PartitionDatasetInput
        
        def _run(
            self,
            dataset_path: str,
            output_prefix: str,
            smiles_column: str = "SMILES",
            label_column: str = "Label",
            test_ratio: float = 0.3,
            valid_ratio: float = 0.1,
            method: str = "skeleton",
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            result = partition_dataset(
                dataset_path=dataset_path,
                output_prefix=output_prefix,
                smiles_column=smiles_column,
                label_column=label_column,
                test_ratio=test_ratio,
                valid_ratio=valid_ratio,
                method=method
            )
            return json.dumps(result, indent=2)
    
    
    class PharmProfilerTool(BaseTool):
        """Tool for virtual screening."""
        
        name: str = "pharm_profiler_screening"
        description: str = """Perform ligand-based virtual screening using Ouroboros encoding.
        Search for molecules with similar pharmacological profiles in compound libraries.
        Use for hit identification or target prediction."""
        args_schema: Type[BaseModel] = PharmProfilerInput
        
        def _run(
            self,
            compound_library_path: str,
            profile_path: str,
            job_name: str = "virtual_screening",
            model_name: str = "Ouroboros_M1c",
            smiles_column: str = "SMILES",
            label_column: str = "Target",
            probe_cluster: bool = True,
            flooding: float = 0.5,
            keep_top: int = 1000,
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            config = get_config()
            model_path = config.get_model_path(model_name)
            
            result = pharm_profiler_screening(
                model_path=str(model_path),
                compound_library_path=compound_library_path,
                profile_path=profile_path,
                job_name=job_name,
                smiles_column=smiles_column,
                label_column=label_column,
                probe_cluster=probe_cluster,
                flooding=flooding,
                keep_top=keep_top
            )
            return json.dumps(result, indent=2)
    
    
    class PropertyPredictorTool(BaseTool):
        """Tool for predicting molecular properties."""
        
        name: str = "predict_properties"
        description: str = """Predict molecular properties using trained Ouroboros predictors.
        Can predict solubility, lipophilicity, synthetic accessibility, and custom properties."""
        args_schema: Type[BaseModel] = PredictPropertiesInput
        
        def _run(
            self,
            dataset_path: str,
            model_name: str = "Ouroboros_M1c",
            smiles_column: str = "SMILES",
            properties: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            config = get_config()
            model_path = config.get_model_path(model_name)
            
            result = predict_properties(
                model_path=str(model_path),
                dataset_path=dataset_path,
                smiles_column=smiles_column,
                properties=properties
            )
            return json.dumps(result, indent=2)
    
    
    class ChemicalExplorationTool(BaseTool):
        """Tool for chemical space exploration."""
        
        name: str = "chemical_exploration"
        description: str = """Explore chemical space from a starting molecule.
        Generate novel analogs through scaffold hopping or property optimization.
        Returns generated molecules with similarity scores."""
        args_schema: Type[BaseModel] = ChemicalExplorationInput
        
        def _run(
            self,
            start_smiles: str,
            job_name: str = "exploration",
            model_name: str = "Ouroboros_M1c",
            mode: str = "scaffold_hopping",
            navigator_properties: Optional[List[str]] = None,
            replica_num: int = 10,
            steps: int = 600,
            temperature: float = 0.6,
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            config = get_config()
            model_path = config.get_model_path(model_name)
            
            result = chemical_exploration(
                start_smiles=start_smiles,
                model_path=str(model_path),
                job_name=job_name,
                mode=mode,
                navigator_properties=navigator_properties,
                replica_num=replica_num,
                steps=steps,
                temperature=temperature
            )
            return json.dumps(result, indent=2)
    
    
    class ChemicalMigrationTool(BaseTool):
        """Tool for chemical migration between molecules."""
        
        name: str = "chemical_migration"
        description: str = """Generate molecules along a path from start to reference molecule.
        Useful for understanding structure-activity relationships and creating hybrid molecules."""
        args_schema: Type[BaseModel] = ChemicalMigrationInput
        
        def _run(
            self,
            ref_smiles: str,
            start_smiles: Optional[str] = None,
            job_name: str = "migration",
            model_name: str = "Ouroboros_M1c",
            mode: str = "migration",
            navigator_properties: Optional[List[str]] = None,
            replica_num: int = 10,
            steps: int = 600,
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            config = get_config()
            model_path = config.get_model_path(model_name)
            
            result = chemical_migration(
                ref_smiles=ref_smiles,
                model_path=str(model_path),
                job_name=job_name,
                start_smiles=start_smiles,
                mode=mode,
                navigator_properties=navigator_properties,
                replica_num=replica_num,
                steps=steps
            )
            return json.dumps(result, indent=2)
    
    
    class ChemicalFusionTool(BaseTool):
        """Tool for fusing molecules from different targets."""
        
        name: str = "chemical_fusion"
        description: str = """Fuse molecules from two target groups to create chimeric molecules.
        Design multi-target drugs by combining properties from different ligand sets."""
        args_schema: Type[BaseModel] = ChemicalFusionInput
        
        def _run(
            self,
            probe_dataset_path: str,
            fusion_targets: List[str],
            job_name: str = "fusion",
            model_name: str = "Ouroboros_M1c",
            smiles_column: str = "SMILES",
            target_column: str = "Target",
            fusion_temperature: float = 0.6,
            run_manager: Optional[CallbackManagerForToolRun] = None
        ) -> str:
            config = get_config()
            model_path = config.get_model_path(model_name)
            
            result = chemical_fusion(
                probe_dataset_path=probe_dataset_path,
                fusion_targets=fusion_targets,
                model_path=str(model_path),
                job_name=job_name,
                smiles_column=smiles_column,
                target_column=target_column,
                fusion_temperature=fusion_temperature
            )
            return json.dumps(result, indent=2)


def get_langchain_tools() -> List[BaseTool]:
    """
    Get all Ouroboros tools as LangChain Tool objects.
    
    Returns:
        List of LangChain BaseTool instances.
    
    Example:
        >>> from langchain.agents import initialize_agent, AgentType
        >>> from langchain_openai import ChatOpenAI
        >>> 
        >>> tools = get_langchain_tools()
        >>> llm = ChatOpenAI(model="gpt-4")
        >>> agent = initialize_agent(tools, llm, agent=AgentType.OPENAI_FUNCTIONS)
        >>> agent.run("Validate this SMILES: CCO")
    """
    if not LANGCHAIN_AVAILABLE:
        raise ImportError(
            "LangChain is not installed. Install with: pip install langchain langchain-core"
        )
    
    return [
        ValidateSmilesTool(),
        BatchValidateSmilesTool(),
        PartitionDatasetTool(),
        PharmProfilerTool(),
        PropertyPredictorTool(),
        ChemicalExplorationTool(),
        ChemicalMigrationTool(),
        ChemicalFusionTool(),
    ]
