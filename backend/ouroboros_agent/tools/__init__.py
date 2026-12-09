"""
Tool definitions for LLM Agent integration.

This module provides:
- OpenAI/Claude compatible function definitions
- LangChain Tool wrappers
- Unified tool executor
- Model caching utilities
"""

from ouroboros_agent.tools.openai_tools import (
    get_openai_tools,
    get_tool_by_name,
    get_anthropic_tools,
    OUROBOROS_TOOLS
)

# Conditional imports for optional dependencies
try:
    from ouroboros_agent.tools.langchain_tools import (
        get_langchain_tools,
        ValidateSmilesTool,
        PharmProfilerTool,
        PropertyPredictorTool,
        ChemicalExplorationTool,
        ChemicalMigrationTool,
        ChemicalFusionTool,
        LANGCHAIN_AVAILABLE
    )
except ImportError:
    LANGCHAIN_AVAILABLE = False
    get_langchain_tools = None

from ouroboros_agent.tools.executor import (
    ToolExecutor,
    get_executor,
    execute_tool,
    execute_tool_from_json,
    execute_tool_async,
    execute_tools_parallel,
    handle_openai_tool_call,
    handle_anthropic_tool_use,
)

from ouroboros_agent.tools.model_cache import (
    ModelCache,
    get_cached_encoder,
    get_cached_generator,
    preload_models,
    clear_model_cache,
)

__all__ = [
    # OpenAI tools
    "get_openai_tools",
    "get_tool_by_name",
    "get_anthropic_tools",
    "OUROBOROS_TOOLS",
    # LangChain tools
    "get_langchain_tools",
    "LANGCHAIN_AVAILABLE",
    # Tool executor
    "ToolExecutor",
    "get_executor",
    "execute_tool",
    "execute_tool_from_json",
    "execute_tool_async",
    "execute_tools_parallel",
    "handle_openai_tool_call",
    "handle_anthropic_tool_use",
    # Model cache
    "ModelCache",
    "get_cached_encoder",
    "get_cached_generator",
    "preload_models",
    "clear_model_cache",
]
