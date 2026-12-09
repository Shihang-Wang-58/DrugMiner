"""Compatibility exports for the canonical core tool contracts."""

from ouroboros_agent.core.tooling import (
    ExecutionContext,
    ToolArgumentValidationError,
    ToolResult,
    ToolSpec,
    execute_registered_tool,
    get_registered_openai_tools,
    get_tool_spec,
    list_tool_specs,
    register_tool,
    validate_tool_arguments,
)

__all__ = [
    "ExecutionContext",
    "ToolArgumentValidationError",
    "ToolResult",
    "ToolSpec",
    "execute_registered_tool",
    "get_registered_openai_tools",
    "get_tool_spec",
    "list_tool_specs",
    "register_tool",
    "validate_tool_arguments",
]
