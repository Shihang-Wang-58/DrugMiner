"""
Ouroboros Agent - Python API wrapper for Ouroboros molecular modeling tools.

This package provides:
- Core functions for virtual screening, property modeling, and molecular generation
- FastAPI service for LLM Agent integration
- OpenAI/Claude compatible tool definitions
- LangChain Tool wrappers
- MCP (Model Context Protocol) server
- Ready-to-use LLM agents with system prompts

Author: Ouroboros Team
License: MIT
"""

# Light-weight imports that don't require torch/dgl
from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles
from ouroboros_agent.config import get_config, init_config

__version__ = "0.3.0"

__all__ = [
    # Config
    "get_config",
    "init_config",
    # Screening (lazy loaded)
    "pharm_profiler_screening",
    "calculate_similarity",
    # Modeling (lazy loaded)
    "train_property_model",
    "predict_properties",
    # Generation (lazy loaded)
    "chemical_exploration",
    "chemical_migration",
    "chemical_fusion",
    "check_molecule_reconstruction",
    # Utils
    "partition_dataset",
    "validate_smiles",
    "batch_validate_smiles",
    # Agent (lazy loaded)
    "create_openai_agent",
    "create_anthropic_agent",
    "OuroborosOpenAIAgent",
    "OuroborosAnthropicAgent",
    # Web UI (lazy loaded)
    "run_web_ui",
    "create_web_ui",
]


def __getattr__(name):
    """Lazy loading for heavy modules that require torch/dgl."""
    if name == "pharm_profiler_screening":
        from ouroboros_agent.core.screening import pharm_profiler_screening
        return pharm_profiler_screening
    elif name == "calculate_similarity":
        from ouroboros_agent.core.screening import calculate_similarity
        return calculate_similarity
    elif name == "train_property_model":
        from ouroboros_agent.core.modeling import train_property_model
        return train_property_model
    elif name == "predict_properties":
        from ouroboros_agent.core.modeling import predict_properties
        return predict_properties
    elif name == "chemical_exploration":
        from ouroboros_agent.core.generation import chemical_exploration
        return chemical_exploration
    elif name == "chemical_migration":
        from ouroboros_agent.core.generation import chemical_migration
        return chemical_migration
    elif name == "chemical_fusion":
        from ouroboros_agent.core.generation import chemical_fusion
        return chemical_fusion
    elif name == "check_molecule_reconstruction":
        from ouroboros_agent.core.generation import check_molecule_reconstruction
        return check_molecule_reconstruction
    elif name == "partition_dataset":
        from ouroboros_agent.core.utils import partition_dataset
        return partition_dataset
    # Agent lazy loading
    elif name == "create_openai_agent":
        from ouroboros_agent.agent.openai_agent import create_openai_agent
        return create_openai_agent
    elif name == "create_anthropic_agent":
        from ouroboros_agent.agent.anthropic_agent import create_anthropic_agent
        return create_anthropic_agent
    elif name == "OuroborosOpenAIAgent":
        from ouroboros_agent.agent.openai_agent import OuroborosOpenAIAgent
        return OuroborosOpenAIAgent
    elif name == "OuroborosAnthropicAgent":
        from ouroboros_agent.agent.anthropic_agent import OuroborosAnthropicAgent
        return OuroborosAnthropicAgent
    # Web UI lazy loading
    elif name == "run_web_ui":
        from ouroboros_agent.web.app import run_web_ui
        return run_web_ui
    elif name == "create_web_ui":
        from ouroboros_agent.web.app import create_web_ui
        return create_web_ui
    raise AttributeError(f"module 'ouroboros_agent' has no attribute {name!r}")
