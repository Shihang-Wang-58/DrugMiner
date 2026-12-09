"""
Tool Executor - Unified execution layer for all Ouroboros tools.

This module provides a unified interface for executing tools from:
- OpenAI function calling
- LangChain tool invocations
- MCP server calls
- Direct API calls

It handles parameter validation, model loading, and result formatting.
"""

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
from functools import lru_cache

from ouroboros_agent.config import get_config

# =============================================================================
# Global GPU Lock for Concurrent Access Protection
# =============================================================================
# This lock prevents multiple requests from accessing GPU-based models 
# simultaneously, which can cause PyTorch FX trace conflicts.
# Affected operations: chemical_exploration, chemical_migration, chemical_fusion,
# check_molecule_reconstruction, calculate_similarity_ouroboros, predict_properties

_gpu_lock = threading.Lock()
_gpu_tools = {
    "chemical_exploration",
    "chemical_migration", 
    "chemical_fusion",
    "check_molecule_reconstruction",
    "calculate_similarity_ouroboros",
    "predict_properties",
    "predict_smiles_properties",
    "train_property_model",
    "pharm_profiler_screening",
    "predict_affinity",
    "batch_predict_affinity"
}
from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles, partition_dataset
from ouroboros_agent.core.screening import (
    pharm_profiler_screening,
    calculate_similarity,
    calculate_similarity_ouroboros
)
from ouroboros_agent.core.modeling import train_property_model, predict_properties
from ouroboros_agent.core.research_providers import ProviderError
from ouroboros_agent.core.generation import (
    check_molecule_reconstruction,
    chemical_exploration,
    chemical_migration,
    chemical_fusion
)
from ouroboros_agent.core.report import generate_experiment_report, ReportGenerator
from ouroboros_agent.core.database_search import (
    search_chembl,
    search_pubchem,
    get_protein_sequence,
    search_drugbank
)


from ouroboros_agent.tools.registry import register_all_tools
from ouroboros_agent.tools.tooling import (
    ExecutionContext,
    ToolArgumentValidationError,
    execute_registered_tool,
    get_tool_spec,
    list_tool_specs,
)


logger = logging.getLogger(__name__)


class ToolExecutor:
    """
    Unified executor for Ouroboros tools.
    
    Provides a single entry point for executing any tool with proper
    parameter handling and error management.
    
    Example:
        >>> executor = ToolExecutor()
        >>> result = executor.execute("validate_smiles", {"smiles": "CCO"})
        >>> print(result)
        {"valid": True, "canonical_smiles": "CCO", ...}
    """
    
    # Tool registry mapping names to handlers
    TOOLS = {
        "validate_smiles",
        "batch_validate_smiles",
        "partition_dataset",
        "calculate_similarity",
        "calculate_similarity_ouroboros",
        "pharm_profiler_screening",
        "train_property_model",
        "predict_properties",
        "predict_smiles_properties",
        "check_molecule_reconstruction",
        "chemical_exploration",
        "chemical_migration",
        "chemical_fusion",
        "generate_report",
        # Affinity prediction tools
        "predict_affinity",
        "batch_predict_affinity",
        # Database search tools
        "search_chembl",
        "search_pubchem",
        "get_protein_sequence",
        "search_drugbank",
        # Result reading tools
        "read_generation_results",
        "list_generation_jobs",
    }
    
    def __init__(self, default_model: str = "Ouroboros_M1c"):
        """
        Initialize the executor.
        
        Args:
            default_model: Default model to use for tools that require one.
        """
        self.default_model = default_model
        self.config = get_config()
    
    def list_tools(self) -> List[str]:
        """Return all available legacy and canonical tool names."""
        register_all_tools()
        return sorted(self.TOOLS | {spec.name for spec in list_tool_specs()})
    
    def get_model_path(self, model_name: Optional[str] = None) -> str:
        """Get the path to a model."""
        name = model_name or self.default_model
        return str(self.config.get_model_path(name))
    
    def _predict_smiles_directly(
        self,
        smiles_list: List[str],
        properties: Optional[List[str]] = None,
        model_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Predict properties for SMILES strings directly without needing a file.
        
        Args:
            smiles_list: List of SMILES strings
            properties: List of properties to predict
            model_name: Model to use
            
        Returns:
            Dict with predictions for each molecule
        """
        import tempfile
        import pandas as pd
        from pathlib import Path
        
        model_path = Path(self.get_model_path(model_name))
        
        # First validate all SMILES
        validated = []
        invalid = []
        for smi in smiles_list:
            result = validate_smiles(smi)
            if result.get("valid"):
                validated.append({
                    "input_smiles": smi,
                    "canonical_smiles": result.get("canonical_smiles", smi),
                    "molecular_weight": result.get("molecular_weight"),
                    "qed": result.get("qed"),
                    "sa_score": result.get("sa_score")
                })
            else:
                invalid.append(smi)
        
        if not validated:
            return {
                "status": "error",
                "message": "No valid SMILES provided",
                "invalid_smiles": invalid
            }
        
        # Find available predictors
        available_predictors = []
        for item in model_path.iterdir():
            if item.is_dir() and (item / "Decoder.pt").exists():
                available_predictors.append(item.name)
        
        if properties:
            # Filter to requested properties
            predictors_to_use = []
            for prop in properties:
                matches = [p for p in available_predictors if p.lower().startswith(prop.lower())]
                predictors_to_use.extend(matches)
            predictors_to_use = list(set(predictors_to_use))
        else:
            predictors_to_use = available_predictors
        
        # Create temporary file for predictions
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            temp_path = f.name
            df = pd.DataFrame([{"SMILES": v["canonical_smiles"]} for v in validated])
            df.to_csv(f, index=False)
        
        try:
            # Run predictions
            result = predict_properties(
                model_path=str(model_path),
                dataset_path=temp_path,
                smiles_column="SMILES",
                properties=properties
            )
            
            # Load results and format
            results_df = pd.read_csv(result["results_path"])
            
            # Build response
            predictions = []
            for i, v in enumerate(validated):
                pred = {
                    "smiles": v["input_smiles"],
                    "canonical_smiles": v["canonical_smiles"],
                    "molecular_weight": v.get("molecular_weight"),
                    "qed": v.get("qed"),
                    "sa_score": v.get("sa_score"),
                    "predictions": {}
                }
                
                # Add predictions from results
                row = results_df.iloc[i]
                for col in results_df.columns:
                    if col != "SMILES" and not col.startswith("_"):
                        val = row[col]
                        if pd.notna(val):
                            pred["predictions"][col] = float(val) if isinstance(val, (int, float)) else val
                
                predictions.append(pred)
            
            # Clean up temp files
            import os
            os.unlink(temp_path)
            if Path(result["results_path"]).exists():
                os.unlink(result["results_path"])
            
            return {
                "status": "success",
                "num_molecules": len(predictions),
                "predictors_used": predictors_to_use,
                "available_predictors": available_predictors,
                "predictions": predictions,
                "invalid_smiles": invalid if invalid else None
            }
            
        except Exception as e:
            import os
            if Path(temp_path).exists():
                os.unlink(temp_path)
            return {
                "status": "error",
                "message": str(e),
                "validated_smiles": [v["canonical_smiles"] for v in validated]
            }
    
    def execute(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        as_json: bool = False,
        context: Optional[ExecutionContext] = None,
    ) -> Union[Dict[str, Any], str]:
        """
        Execute a tool by name.
        
        Args:
            tool_name: Name of the tool to execute.
            arguments: Dictionary of arguments for the tool.
            as_json: If True, return result as JSON string.
        
        Returns:
            Tool result as dict or JSON string.
        
        Raises:
            ValueError: If tool_name is not recognized.
        
        Example:
            >>> executor = ToolExecutor()
            >>> result = executor.execute("validate_smiles", {"smiles": "CCO"})
            >>> result = executor.execute("chemical_exploration", {
            ...     "start_smiles": "c1ccccc1",
            ...     "mode": "scaffold_hopping"
            ... })
        """
        register_all_tools()
        if tool_name not in self.TOOLS and get_tool_spec(tool_name) is None:
            raise ValueError(f"Unknown tool: {tool_name}. Available: {self.list_tools()}")
        
        logger.info(f"Executing tool: {tool_name}")
        logger.debug(f"Arguments: {arguments}")
        
        # Use GPU lock for GPU-intensive tools to prevent concurrent access conflicts
        use_lock = tool_name in _gpu_tools
        
        try:
            if use_lock:
                logger.info(f"Acquiring GPU lock for {tool_name}...")
                with _gpu_lock:
                    logger.info(f"GPU lock acquired for {tool_name}")
                    result = self._dispatch(tool_name, arguments, context)
            else:
                result = self._dispatch(tool_name, arguments, context)
        except ToolArgumentValidationError as exc:
            logger.warning("Rejected invalid tool arguments for %s: %s", tool_name, exc)
            result = exc.to_result()
        except ProviderError as exc:
            logger.warning("Provider request failed for %s: %s", tool_name, exc)
            result = {
                "status": "error",
                "error": str(exc),
                "message": str(exc),
                "tool": tool_name,
                "retryable": exc.retryable,
                "retry_notice": exc.retry_notice,
            }
        except Exception as e:
            logger.error(f"Tool execution failed: {e}")
            result = {"error": str(e), "tool": tool_name}
        
        if as_json:
            return json.dumps(result, indent=2)
        return result
    
    def _dispatch(
        self,
        tool_name: str,
        args: Dict[str, Any],
        context: Optional[ExecutionContext] = None,
    ) -> Dict[str, Any]:
        """Dispatch through the canonical registry."""
        if get_tool_spec(tool_name) is not None:
            return execute_registered_tool(tool_name, args, context)
        return self._dispatch_legacy(tool_name, args)

    def _dispatch_legacy(
        self,
        tool_name: str,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute a legacy implementation behind a canonical ToolSpec."""

        # =====================================================================
        # Utility Tools
        # =====================================================================
        
        if tool_name == "validate_smiles":
            return validate_smiles(args["smiles"])
        
        elif tool_name == "batch_validate_smiles":
            return batch_validate_smiles(args["smiles_list"])
        
        elif tool_name == "partition_dataset":
            return partition_dataset(
                dataset_path=args["dataset_path"],
                output_prefix=args["output_prefix"],
                smiles_column=args.get("smiles_column", "SMILES"),
                label_column=args.get("label_column", "Label"),
                test_ratio=args.get("test_ratio", 0.3),
                valid_ratio=args.get("valid_ratio", 0.1),
                method=args.get("method", "skeleton")
            )
        
        elif tool_name == "calculate_similarity":
            return calculate_similarity(
                args["smiles1"],
                args["smiles2"]
            )
        
        elif tool_name == "calculate_similarity_ouroboros":
            model_name = args.get("model_name", self.default_model)
            return calculate_similarity_ouroboros(
                smiles1=args["smiles1"],
                smiles2=args["smiles2"],
                model_path=self.get_model_path(model_name),
                metric=args.get("metric", "Cosine")
            )
        
        # =====================================================================
        # Screening Tools
        # =====================================================================
        
        elif tool_name == "pharm_profiler_screening":
            model_name = args.get("model_name", self.default_model)
            return pharm_profiler_screening(
                model_path=self.get_model_path(model_name),
                compound_library_path=args["compound_library_path"],
                profile_path=args["profile_path"],
                job_name=args.get("job_name", "virtual_screening"),
                smiles_column=args.get("smiles_column", "SMILES"),
                label_column=args.get("label_column", "Target"),
                probe_cluster=args.get("probe_cluster", True),
                flooding=args.get("flooding", 0.5),
                keep_top=args.get("keep_top", 1000)
            )
        
        # =====================================================================
        # Modeling Tools
        # =====================================================================
        
        elif tool_name == "train_property_model":
            model_name = args.get("model_name", self.default_model)
            return train_property_model(
                model_path=self.get_model_path(model_name),
                property_name=args["property_name"],
                train_dataset_path=args["train_dataset_path"],
                valid_dataset_path=args.get("valid_dataset_path"),
                test_dataset_path=args.get("test_dataset_path"),
                smiles_column=args.get("smiles_column", "SMILES"),
                label_column=args.get("label_column", "Label"),
                epochs=args.get("epochs", 80),
                batch_size=args.get("batch_size"),
                output_dir=args.get("output_dir")
            )
        
        elif tool_name == "predict_properties":
            model_name = args.get("model_name", self.default_model)
            return predict_properties(
                model_path=self.get_model_path(model_name),
                dataset_path=args["dataset_path"],
                smiles_column=args.get("smiles_column", "SMILES"),
                properties=args.get("properties")
            )
        
        elif tool_name == "predict_smiles_properties":
            # Direct SMILES input - create temp CSV and call predict_properties
            smiles_list = args["smiles_list"]
            properties = args.get("properties")
            model_name = args.get("model_name", self.default_model)
            
            return self._predict_smiles_directly(
                smiles_list=smiles_list,
                properties=properties,
                model_name=model_name
            )
        
        # =====================================================================
        # Generation Tools
        # =====================================================================
        
        elif tool_name == "check_molecule_reconstruction":
            model_name = args.get("model_name", self.default_model)
            return check_molecule_reconstruction(
                smiles=args["smiles"],
                model_path=self.get_model_path(model_name),
                job_name=args.get("job_name", "check")
            )
        
        elif tool_name == "chemical_exploration":
            model_name = args.get("model_name", self.default_model)
            return chemical_exploration(
                start_smiles=args["start_smiles"],
                model_path=self.get_model_path(model_name),
                job_name=args.get("job_name", "exploration"),
                mode=args.get("mode", "scaffold_hopping"),
                navigator_properties=args.get("navigator_properties"),
                replica_num=args.get("replica_num", 10),
                steps=args.get("steps", 600),
                temperature=args.get("temperature", 0.6)
            )
        
        elif tool_name == "chemical_migration":
            model_name = args.get("model_name", self.default_model)
            return chemical_migration(
                ref_smiles=args["ref_smiles"],
                model_path=self.get_model_path(model_name),
                job_name=args.get("job_name", "migration"),
                start_smiles=args.get("start_smiles"),
                mode=args.get("mode", "migration"),
                navigator_properties=args.get("navigator_properties"),
                replica_num=args.get("replica_num", 10),
                steps=args.get("steps", 600)
            )
        
        elif tool_name == "chemical_fusion":
            model_name = args.get("model_name", self.default_model)
            return chemical_fusion(
                probe_dataset_path=args["probe_dataset_path"],
                fusion_targets=args["fusion_targets"],
                model_path=self.get_model_path(model_name),
                job_name=args.get("job_name", "fusion"),
                smiles_column=args.get("smiles_column", "SMILES"),
                target_column=args.get("target_column", "Target"),
                fusion_temperature=args.get("fusion_temperature", 0.6)
            )
        
        # =====================================================================
        # Report Generation Tools
        # =====================================================================
        
        elif tool_name == "generate_report":
            report = generate_experiment_report(
                title=args["title"],
                results=args["results"],
                output_path=args.get("output_path")
            )
            output_path = args.get("output_path")
            if output_path:
                return {
                    "report": report[:2000] + "..." if len(report) > 2000 else report,
                    "saved_to": output_path,
                    "full_length": len(report)
                }
            return {"report": report}
        
        # =====================================================================
        # Affinity Prediction Tools (Boltz2)
        # =====================================================================
        
        elif tool_name == "predict_affinity":
            # Import here to avoid circular imports
            from ouroboros_agent.api.routes.affinity import predict_single_affinity
            return predict_single_affinity(
                protein_sequence=args["protein_sequence"],
                ligand_smiles=args["ligand_smiles"],
                use_msa_server=args.get("use_msa_server", False)
            )
        
        elif tool_name == "batch_predict_affinity":
            from ouroboros_agent.api.routes.affinity import predict_batch_affinity
            return predict_batch_affinity(
                protein_sequence=args["protein_sequence"],
                ligand_smiles_list=args["ligand_smiles_list"],
                top_k=args.get("top_k", 10)
            )
        
        # =====================================================================
        # Database Search Tools
        # =====================================================================
        
        elif tool_name == "search_chembl":
            return search_chembl(
                target_name=args["target_name"],
                activity_type=args.get("activity_type", "IC50"),
                max_activity_value=args.get("max_activity_value", 10000),
                limit=args.get("limit", 50)
            )
        
        elif tool_name == "search_pubchem":
            return search_pubchem(
                query=args["query"],
                search_type=args.get("search_type", "name")
            )
        
        elif tool_name == "get_protein_sequence":
            return get_protein_sequence(args["query"])
        
        elif tool_name == "search_drugbank":
            return search_drugbank(
                query=args["query"],
                search_by=args.get("search_by", "drug")
            )
        
        # =====================================================================
        # Result Reading Tools
        # =====================================================================
        
        elif tool_name == "read_generation_results":
            return self._read_generation_results(
                job_name=args["job_name"],
                top_n=args.get("top_n", 10),
                sort_by=args.get("sort_by", "similarity")
            )
        
        elif tool_name == "list_generation_jobs":
            return self._list_generation_jobs()
        
        else:
            raise ValueError(f"Unhandled tool: {tool_name}")
    
    def _read_generation_results(
        self, 
        job_name: str, 
        top_n: int = 10, 
        sort_by: str = "similarity"
    ) -> Dict[str, Any]:
        """Read results from a molecular generation job."""
        import pandas as pd
        import glob
        
        config = get_config()
        # Get ouroboros root directory
        ouroboros_root = str(config.ouroboros_root) if hasattr(config, 'ouroboros_root') else "."
        
        # Root-level historical CSVs were grouped under research during relocation.
        research_results = Path(os.getenv("DRUGMINER_ROOT", config.ouroboros_root)) / "research" / "analyses"

        # Search for result files - generation saves to current directory with pattern: job_name_*_generation.csv
        patterns = [
            # Current directory (where generation saves)
            f"*{job_name}*.csv",
            f"*{job_name}*_generation.csv",
            f"*{job_name}*_check.csv",
            # Also check subdirectories
            f"{ouroboros_root}/*{job_name}*.csv",
            f"{ouroboros_root}/output/*{job_name}*.csv",
            f"output/*{job_name}*.csv",
            f"results/*{job_name}*.csv",
            str(research_results / f"*{job_name}*.csv"),
        ]
        
        result_files = []
        for pattern in patterns:
            result_files.extend(glob.glob(pattern, recursive=False))
        
        # Remove duplicates
        result_files = list(set(result_files))
        
        if not result_files:
            # List available files to help debug
            available = self._list_generation_jobs()
            return {
                "status": "error",
                "message": f"No result files found for job '{job_name}'. Available jobs: {available.get('jobs', [])}",
                "hint": "Try using list_generation_jobs to see available results"
            }
        
        # Read the most recent file
        result_file = max(result_files, key=lambda x: Path(x).stat().st_mtime)
        
        try:
            df = pd.read_csv(result_file)
            
            # Find SMILES column
            smiles_col = None
            for col in ['SMILES', 'smiles', 'Smiles', 'smi']:
                if col in df.columns:
                    smiles_col = col
                    break
            
            if not smiles_col:
                return {
                    "status": "error", 
                    "message": f"No SMILES column found in {result_file}"
                }
            
            # Sort if possible
            sort_columns = {
                "similarity": ['Cosine', 'cosine', 'similarity', 'Similarity', 'Tanimoto'],
                "novelty": ['novelty', 'Novelty', 'diversity'],
                "druglikeness": ['QED', 'qed', 'druglikeness', 'Druglikeness']
            }
            
            for col in sort_columns.get(sort_by, []):
                if col in df.columns:
                    df = df.sort_values(col, ascending=False)
                    break
            
            # Get top N molecules (limit to prevent token overflow)
            top_n = min(top_n, 10)  # Cap at 10 to avoid overwhelming the LLM
            top_df = df.head(top_n)
            
            molecules = []
            for idx, (_, row) in enumerate(top_df.iterrows()):
                mol = {"rank": idx + 1, "smiles": row[smiles_col]}
                # Add other available properties
                for col in df.columns:
                    if col != smiles_col:
                        val = row[col]
                        if pd.notna(val):
                            # Round float values for readability
                            if isinstance(val, float):
                                mol[col.lower()] = round(float(val), 3)
                            else:
                                mol[col.lower()] = float(val) if isinstance(val, (int, float)) else str(val)
                molecules.append(mol)
            
            return {
                "status": "success",
                "summary": f"Found {len(df)} molecules, returning top {len(molecules)}",
                "job_name": job_name,
                "file": result_file,
                "total_molecules": len(df),
                "returned": len(molecules),
                "molecules": molecules
            }
            
        except Exception as e:
            return {"status": "error", "message": f"Error reading file: {str(e)}"}
    
    def _list_generation_jobs(self) -> Dict[str, Any]:
        """List all available generation job results."""
        import glob
        from datetime import datetime
        
        config = get_config()
        # OuroborosConfig is a dataclass, access attributes directly
        ouroboros_root = str(config.ouroboros_root) if hasattr(config, 'ouroboros_root') else "."
        
        # Root-level historical CSVs were grouped under research during relocation.
        research_results = Path(os.getenv("DRUGMINER_ROOT", config.ouroboros_root)) / "research" / "analyses"

        # Search for result files - generation saves to current directory with pattern: *_generation.csv or *_check.csv
        patterns = [
            # Current directory (most common)
            "*_generation.csv",
            "*_check.csv",
            # Also check subdirectories
            f"{ouroboros_root}/*_generation.csv",
            f"{ouroboros_root}/*_check.csv",
            f"{ouroboros_root}/output/*.csv",
            "output/*.csv",
            "results/*.csv",
            str(research_results / "*_generation.csv"),
            str(research_results / "*_check.csv"),
        ]
        
        jobs = {}
        for pattern in patterns:
            for file_path in glob.glob(pattern, recursive=False):
                path = Path(file_path)
                # Extract job name from filename (remove _Ouroboros_M1c_generation.csv suffix)
                stem = path.stem
                # Parse job name: pattern is usually {job_name}_{model_name}_{type}
                parts = stem.rsplit('_', 2)  # Split from right
                if len(parts) >= 3 and parts[-1] in ['generation', 'check']:
                    job_name = parts[0]  # First part is the job name
                else:
                    job_name = stem
                
                if job_name not in jobs:
                    try:
                        mtime = datetime.fromtimestamp(path.stat().st_mtime)
                        jobs[job_name] = {
                            "file": str(path),
                            "modified": mtime.strftime("%Y-%m-%d %H:%M"),
                            "size_kb": round(path.stat().st_size / 1024, 1)
                        }
                    except:
                        pass
        
        return {
            "status": "success",
            "count": len(jobs),
            "jobs": list(jobs.keys()),
            "details": jobs
        }


# Singleton executor instance
_executor_instance: Optional[ToolExecutor] = None


def get_executor(default_model: str = "Ouroboros_M1c") -> ToolExecutor:
    """
    Get the singleton ToolExecutor instance.
    
    Args:
        default_model: Default model for the executor.
    
    Returns:
        ToolExecutor instance.
    """
    global _executor_instance
    if _executor_instance is None:
        _executor_instance = ToolExecutor(default_model=default_model)
    return _executor_instance


def execute_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    as_json: bool = False,
    context: Optional[ExecutionContext] = None,
) -> Union[Dict[str, Any], str]:
    """
    Convenience function to execute a tool.
    
    Args:
        tool_name: Name of the tool to execute.
        arguments: Dictionary of arguments for the tool.
        as_json: If True, return result as JSON string.
    
    Returns:
        Tool result as dict or JSON string.
    
    Example:
        >>> result = execute_tool("validate_smiles", {"smiles": "CCO"})
        >>> print(result["valid"])
        True
    """
    return get_executor().execute(
        tool_name,
        arguments,
        as_json=as_json,
        context=context,
    )


def execute_tool_from_json(tool_name: str, json_arguments: str) -> str:
    """
    Execute a tool with JSON-encoded arguments.
    
    This is useful for LLM integrations where arguments come as JSON strings.
    
    Args:
        tool_name: Name of the tool to execute.
        json_arguments: JSON string of arguments.
    
    Returns:
        JSON string of the result.
    
    Example:
        >>> result = execute_tool_from_json("validate_smiles", '{"smiles": "CCO"}')
        >>> print(result)
        {"valid": true, "canonical_smiles": "CCO", ...}
    """
    try:
        arguments = json.loads(json_arguments)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON: {e}"})
    
    return get_executor().execute(tool_name, arguments, as_json=True)


# =============================================================================
# Integration helpers
# =============================================================================

def handle_openai_tool_call(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """
    Handle an OpenAI-style tool call.
    
    Args:
        tool_call: OpenAI tool call object with 'function' containing
                   'name' and 'arguments'.
    
    Returns:
        Dict with 'tool_call_id' and 'content' for the response.
    
    Example:
        >>> tool_call = {
        ...     "id": "call_abc123",
        ...     "function": {
        ...         "name": "validate_smiles",
        ...         "arguments": '{"smiles": "CCO"}'
        ...     }
        ... }
        >>> response = handle_openai_tool_call(tool_call)
        >>> # Returns: {"tool_call_id": "call_abc123", "content": '{"valid": true, ...}'}
    """
    function = tool_call.get("function", {})
    tool_name = function.get("name", "")
    arguments_str = function.get("arguments", "{}")
    tool_call_id = tool_call.get("id", "")
    
    result = execute_tool_from_json(tool_name, arguments_str)
    
    return {
        "tool_call_id": tool_call_id,
        "content": result
    }


def handle_anthropic_tool_use(tool_use: Dict[str, Any]) -> Dict[str, Any]:
    """
    Handle an Anthropic-style tool use block.
    
    Args:
        tool_use: Anthropic tool use object with 'name', 'input', and 'id'.
    
    Returns:
        Dict formatted for Anthropic tool_result content block.
    
    Example:
        >>> tool_use = {
        ...     "type": "tool_use",
        ...     "id": "toolu_abc123",
        ...     "name": "validate_smiles",
        ...     "input": {"smiles": "CCO"}
        ... }
        >>> response = handle_anthropic_tool_use(tool_use)
    """
    tool_name = tool_use.get("name", "")
    arguments = tool_use.get("input", {})
    tool_use_id = tool_use.get("id", "")
    
    result = get_executor().execute(tool_name, arguments, as_json=True)
    
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": result
    }


# =============================================================================
# Async support
# =============================================================================

import asyncio
from concurrent.futures import ThreadPoolExecutor

# Thread pool for running sync functions
_thread_pool = ThreadPoolExecutor(max_workers=4)


async def execute_tool_async(
    tool_name: str,
    arguments: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Execute a tool asynchronously.
    
    This wraps the synchronous execute_tool in a thread pool
    to avoid blocking the event loop.
    
    Args:
        tool_name: Name of the tool to execute.
        arguments: Dictionary of arguments for the tool.
    
    Returns:
        Tool result as dict.
    
    Example:
        >>> result = await execute_tool_async("validate_smiles", {"smiles": "CCO"})
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        _thread_pool,
        execute_tool,
        tool_name,
        arguments,
        False  # as_json=False
    )


async def execute_tools_parallel(
    tool_calls: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Execute multiple tool calls in parallel.
    
    Args:
        tool_calls: List of dicts with 'name' and 'arguments' keys.
    
    Returns:
        List of results in the same order.
    
    Example:
        >>> calls = [
        ...     {"name": "validate_smiles", "arguments": {"smiles": "CCO"}},
        ...     {"name": "validate_smiles", "arguments": {"smiles": "c1ccccc1"}}
        ... ]
        >>> results = await execute_tools_parallel(calls)
    """
    tasks = [
        execute_tool_async(call["name"], call["arguments"])
        for call in tool_calls
    ]
    return await asyncio.gather(*tasks)
