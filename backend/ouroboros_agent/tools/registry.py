"""Registration and metadata for the complete DrugMiner tool catalog."""

from typing import Any, Dict, Set

from ouroboros_agent.core.tooling import ExecutionContext, ToolSpec, get_tool_spec, register_tool
from ouroboros_agent.tools.openai_tools import OUROBOROS_TOOLS
from ouroboros_agent.tools.scientific_tools import register_scientific_tools


GPU_TOOLS = {
    "calculate_similarity_ouroboros",
    "pharm_profiler_screening",
    "train_property_model",
    "predict_properties",
    "predict_smiles_properties",
    "check_molecule_reconstruction",
    "chemical_exploration",
    "chemical_migration",
    "chemical_fusion",
    "predict_affinity",
    "batch_predict_affinity",
}

ARTIFACT_TOOLS = {
    "partition_dataset",
    "pharm_profiler_screening",
    "train_property_model",
    "predict_properties",
    "chemical_exploration",
    "chemical_migration",
    "chemical_fusion",
    "generate_report",
}

EXTERNAL_TOOLS = {
    "predict_affinity",
    "batch_predict_affinity",
    "search_chembl",
    "search_pubchem",
    "get_protein_sequence",
    "search_drugbank",
}


def _tags(name: str) -> Set[str]:
    tags = {"drugminer"}
    if "validate" in name:
        tags.update({"molecule", "validation"})
    if "similarity" in name or "screening" in name:
        tags.update({"molecule", "similarity", "screening"})
    if "property" in name or "predict_properties" in name:
        tags.update({"molecule", "modeling", "property"})
    if name in {"chemical_exploration", "chemical_migration", "chemical_fusion", "check_molecule_reconstruction"}:
        tags.update({"molecule", "generation", "design"})
    if "affinity" in name:
        tags.update({"protein", "affinity", "structure"})
    if name.startswith("search_") or name == "get_protein_sequence":
        tags.update({"research", "evidence"})
    if "dataset" in name or name == "partition_dataset":
        tags.update({"data", "dataset_qc"})
    if "report" in name:
        tags.add("report")
    return tags


def _handler(name: str):
    def execute(arguments: Dict[str, Any], context: ExecutionContext):
        from ouroboros_agent.tools.executor import ToolExecutor

        return ToolExecutor()._dispatch_legacy(name, arguments)

    return execute


def register_all_tools() -> None:
    """Register scientific tools first so normalized providers replace legacy duplicates."""
    register_scientific_tools()
    for definition in OUROBOROS_TOOLS:
        function = definition["function"]
        name = function["name"]
        if get_tool_spec(name) is not None:
            continue
        execution_class = "gpu" if name in GPU_TOOLS else ("external" if name in EXTERNAL_TOOLS else "inline")
        spec = ToolSpec(
            name=name,
            description=function["description"],
            parameters=function["parameters"],
            handler=_handler(name),
            tags=_tags(name),
            version="legacy-1",
            execution_class=execution_class,
            timeout_seconds=3600 if execution_class == "gpu" else 60,
            cost_class="high" if execution_class == "gpu" else "low",
            side_effects="artifacts" if name in ARTIFACT_TOOLS else "none",
            provenance_required=name in EXTERNAL_TOOLS,
            license="Boltz2" if "affinity" in name else "Ouroboros/project",
            risk_level="medium" if name in ARTIFACT_TOOLS or execution_class == "gpu" else "low",
        )
        register_tool(spec)

