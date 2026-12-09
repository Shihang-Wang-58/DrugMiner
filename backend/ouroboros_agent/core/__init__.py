"""
Core functionality modules for Ouroboros Agent.

Lazy loading is used to avoid importing heavy dependencies (torch, dgl) 
until they are actually needed.
"""

# Light-weight utils that don't require torch
from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles

__all__ = [
    # Utils (no torch required)
    "validate_smiles",
    "batch_validate_smiles",
    # Heavy functions (lazy loaded)
    "pharm_profiler_screening",
    "train_property_model", 
    "predict_properties",
    "chemical_exploration",
    "chemical_migration",
    "chemical_fusion",
    "check_molecule_reconstruction",
    "partition_dataset",
]


def __getattr__(name):
    """Lazy loading for heavy modules that require torch."""
    if name == "pharm_profiler_screening":
        from ouroboros_agent.core.screening import pharm_profiler_screening
        return pharm_profiler_screening
    elif name in ("train_property_model", "predict_properties"):
        from ouroboros_agent.core import modeling
        return getattr(modeling, name)
    elif name in ("chemical_exploration", "chemical_migration", "chemical_fusion", "check_molecule_reconstruction"):
        from ouroboros_agent.core import generation
        return getattr(generation, name)
    elif name == "partition_dataset":
        from ouroboros_agent.core.utils import partition_dataset
        return partition_dataset
    raise AttributeError(f"module 'ouroboros_agent.core' has no attribute {name!r}")
