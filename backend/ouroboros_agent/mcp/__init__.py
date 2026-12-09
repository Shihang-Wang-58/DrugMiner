"""
MCP (Model Context Protocol) Server for Ouroboros.

This module implements an MCP server that exposes Ouroboros functionality
to MCP-compatible clients like Claude Desktop, Cursor, etc.
"""

from ouroboros_agent.mcp.server import (
    create_mcp_server,
    run_mcp_server,
    OuroborosMCPServer
)

__all__ = [
    "create_mcp_server",
    "run_mcp_server", 
    "OuroborosMCPServer"
]
