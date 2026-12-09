"""
MCP Server implementation for Ouroboros.

This server exposes Ouroboros tools via the Model Context Protocol (MCP),
enabling integration with Claude Desktop, Cursor, and other MCP clients.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Add ouroboros to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ouroboros"))

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import (
        Tool,
        TextContent,
        CallToolResult,
        CallToolRequest,
        ListToolsRequest,
        ListToolsResult,
    )
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    Server = None


from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles, partition_dataset
from ouroboros_agent.core.screening import pharm_profiler_screening
from ouroboros_agent.core.modeling import train_property_model, predict_properties
from ouroboros_agent.core.generation import (
    check_molecule_reconstruction,
    chemical_exploration,
    chemical_migration,
    chemical_fusion
)
from ouroboros_agent.config import get_config, init_config
from ouroboros_agent.core.tooling import ExecutionContext, execute_registered_tool, list_tool_specs
from ouroboros_agent.tools.registry import register_all_tools


# =============================================================================
# Tool Definitions for MCP
# =============================================================================

MCP_TOOLS = [
    {
        "name": "validate_smiles",
        "description": "Validate a SMILES string and get molecular information including canonical SMILES, molecular weight, and atom count.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "smiles": {
                    "type": "string",
                    "description": "The SMILES string to validate"
                }
            },
            "required": ["smiles"]
        }
    },
    {
        "name": "batch_validate_smiles",
        "description": "Validate multiple SMILES strings at once.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "smiles_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of SMILES strings to validate"
                }
            },
            "required": ["smiles_list"]
        }
    },
    {
        "name": "partition_dataset",
        "description": "Split a molecular dataset into train/validation/test sets using scaffold-based splitting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dataset_path": {"type": "string", "description": "Path to dataset CSV"},
                "output_prefix": {"type": "string", "description": "Output filename prefix"},
                "smiles_column": {"type": "string", "default": "SMILES"},
                "label_column": {"type": "string", "default": "Label"},
                "test_ratio": {"type": "number", "default": 0.3},
                "valid_ratio": {"type": "number", "default": 0.1},
                "method": {"type": "string", "default": "skeleton"}
            },
            "required": ["dataset_path", "output_prefix"]
        }
    },
    {
        "name": "pharm_profiler_screening",
        "description": "Perform ligand-based virtual screening using Ouroboros encoding to find molecules with similar pharmacological profiles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "compound_library_path": {"type": "string", "description": "Path to compound library CSV"},
                "profile_path": {"type": "string", "description": "Path to profile CSV with reference molecules"},
                "job_name": {"type": "string", "default": "virtual_screening"},
                "model_name": {"type": "string", "default": "Ouroboros_M1c"},
                "smiles_column": {"type": "string", "default": "SMILES"},
                "label_column": {"type": "string", "default": "Target"},
                "probe_cluster": {"type": "boolean", "default": True},
                "flooding": {"type": "number", "default": 0.5},
                "keep_top": {"type": "integer", "default": 1000}
            },
            "required": ["compound_library_path", "profile_path"]
        }
    },
    {
        "name": "predict_properties",
        "description": "Predict molecular properties (solubility, lipophilicity, etc.) using trained Ouroboros models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dataset_path": {"type": "string", "description": "Path to dataset CSV"},
                "model_name": {"type": "string", "default": "Ouroboros_M1c"},
                "smiles_column": {"type": "string", "default": "SMILES"},
                "properties": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Properties to predict (all if not specified)"
                }
            },
            "required": ["dataset_path"]
        }
    },
    {
        "name": "check_molecule_reconstruction",
        "description": "Check if Ouroboros can reconstruct a molecule from its encoding. Similarity > 0.9 is excellent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "smiles": {"type": "string", "description": "SMILES to check"},
                "model_name": {"type": "string", "default": "Ouroboros_M1c"},
                "job_name": {"type": "string", "default": "check"}
            },
            "required": ["smiles"]
        }
    },
    {
        "name": "chemical_exploration",
        "description": "Explore chemical space from a starting molecule. Generate novel analogs through scaffold hopping or property optimization.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_smiles": {"type": "string", "description": "Starting molecule SMILES"},
                "job_name": {"type": "string", "default": "exploration"},
                "model_name": {"type": "string", "default": "Ouroboros_M1c"},
                "mode": {
                    "type": "string",
                    "enum": ["scaffold_hopping", "directional_optimization", "directional_scaffold_hopping"],
                    "default": "scaffold_hopping"
                },
                "navigator_properties": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Properties to optimize"
                },
                "replica_num": {"type": "integer", "default": 10},
                "steps": {"type": "integer", "default": 600},
                "temperature": {"type": "number", "default": 0.6}
            },
            "required": ["start_smiles"]
        }
    },
    {
        "name": "chemical_migration",
        "description": "Generate molecules along a path from start to reference molecule.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref_smiles": {"type": "string", "description": "Reference molecule SMILES"},
                "start_smiles": {"type": "string", "description": "Starting molecule SMILES"},
                "job_name": {"type": "string", "default": "migration"},
                "model_name": {"type": "string", "default": "Ouroboros_M1c"},
                "mode": {"type": "string", "default": "migration"},
                "replica_num": {"type": "integer", "default": 10},
                "steps": {"type": "integer", "default": 600}
            },
            "required": ["ref_smiles"]
        }
    },
    {
        "name": "chemical_fusion",
        "description": "Fuse molecules from two target groups to create chimeric molecules with dual activity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "probe_dataset_path": {"type": "string", "description": "Path to probe dataset CSV"},
                "fusion_targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Two target names to fuse"
                },
                "job_name": {"type": "string", "default": "fusion"},
                "model_name": {"type": "string", "default": "Ouroboros_M1c"},
                "smiles_column": {"type": "string", "default": "SMILES"},
                "target_column": {"type": "string", "default": "Target"},
                "fusion_temperature": {"type": "number", "default": 0.6}
            },
            "required": ["probe_dataset_path", "fusion_targets"]
        }
    }
]


class OuroborosMCPServer:
    """MCP Server for Ouroboros molecular modeling tools."""
    
    def __init__(self, ouroboros_root: Optional[str] = None):
        """
        Initialize the MCP server.
        
        Args:
            ouroboros_root: Root directory of Ouroboros installation.
        """
        if not MCP_AVAILABLE:
            raise ImportError(
                "MCP package not installed. Install with: pip install mcp"
            )
        
        self.server = Server("ouroboros-mcp")
        
        # Initialize configuration
        if ouroboros_root:
            init_config(ouroboros_root=ouroboros_root)

        register_all_tools()
        configured = {
            item.strip()
            for item in os.getenv("DRUGMINER_MCP_TOOL_ALLOWLIST", "").split(",")
            if item.strip()
        }
        default_safe = {
            "validate_smiles",
            "batch_validate_smiles",
            "calculate_similarity",
            "search_literature",
            "get_literature_article",
            "get_article_citations",
            "get_article_references",
            "get_protein_sequence",
            "search_chembl",
            "get_chembl_activities",
            "search_pubchem",
            "get_pdb_structure",
            "search_pdb_by_uniprot",
            "search_open_targets",
            "search_clinical_trials",
        }
        allowed = configured or default_safe
        self.tool_specs = {
            spec.name: spec
            for spec in list_tool_specs()
            if spec.name in allowed and spec.side_effects == "none" and spec.risk_level == "low"
        }
        
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Set up MCP request handlers."""
        
        @self.server.list_tools()
        async def list_tools() -> List[Tool]:
            """Return list of available tools."""
            return [
                Tool(
                    name=spec.name,
                    description=spec.description,
                    inputSchema=spec.parameters,
                )
                for spec in self.tool_specs.values()
            ]
        
        @self.server.call_tool()
        async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
            """Handle tool calls."""
            try:
                result = await self._execute_tool(name, arguments)
                return [TextContent(
                    type="text",
                    text=json.dumps(result, indent=2)
                )]
            except Exception as e:
                return [TextContent(
                    type="text",
                    text=json.dumps({"error": str(e)}, indent=2)
                )]
    
    async def _execute_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool by name."""
        if name not in self.tool_specs:
            raise ValueError("MCP tool is unavailable or not allowlisted: %s" % name)
        return execute_registered_tool(name, args, ExecutionContext())

        # Legacy implementation retained below for source compatibility; the
        # canonical registry return above is the only reachable execution path.
        config = get_config()
        
        if name == "validate_smiles":
            return validate_smiles(args["smiles"])
        
        elif name == "batch_validate_smiles":
            return batch_validate_smiles(args["smiles_list"])
        
        elif name == "partition_dataset":
            return partition_dataset(
                dataset_path=args["dataset_path"],
                output_prefix=args["output_prefix"],
                smiles_column=args.get("smiles_column", "SMILES"),
                label_column=args.get("label_column", "Label"),
                test_ratio=args.get("test_ratio", 0.3),
                valid_ratio=args.get("valid_ratio", 0.1),
                method=args.get("method", "skeleton")
            )
        
        elif name == "pharm_profiler_screening":
            model_name = args.get("model_name", "Ouroboros_M1c")
            return pharm_profiler_screening(
                model_path=str(config.get_model_path(model_name)),
                compound_library_path=args["compound_library_path"],
                profile_path=args["profile_path"],
                job_name=args.get("job_name", "virtual_screening"),
                smiles_column=args.get("smiles_column", "SMILES"),
                label_column=args.get("label_column", "Target"),
                probe_cluster=args.get("probe_cluster", True),
                flooding=args.get("flooding", 0.5),
                keep_top=args.get("keep_top", 1000)
            )
        
        elif name == "predict_properties":
            model_name = args.get("model_name", "Ouroboros_M1c")
            return predict_properties(
                model_path=str(config.get_model_path(model_name)),
                dataset_path=args["dataset_path"],
                smiles_column=args.get("smiles_column", "SMILES"),
                properties=args.get("properties")
            )
        
        elif name == "check_molecule_reconstruction":
            model_name = args.get("model_name", "Ouroboros_M1c")
            return check_molecule_reconstruction(
                smiles=args["smiles"],
                model_path=str(config.get_model_path(model_name)),
                job_name=args.get("job_name", "check")
            )
        
        elif name == "chemical_exploration":
            model_name = args.get("model_name", "Ouroboros_M1c")
            return chemical_exploration(
                start_smiles=args["start_smiles"],
                model_path=str(config.get_model_path(model_name)),
                job_name=args.get("job_name", "exploration"),
                mode=args.get("mode", "scaffold_hopping"),
                navigator_properties=args.get("navigator_properties"),
                replica_num=args.get("replica_num", 10),
                steps=args.get("steps", 600),
                temperature=args.get("temperature", 0.6)
            )
        
        elif name == "chemical_migration":
            model_name = args.get("model_name", "Ouroboros_M1c")
            return chemical_migration(
                ref_smiles=args["ref_smiles"],
                model_path=str(config.get_model_path(model_name)),
                job_name=args.get("job_name", "migration"),
                start_smiles=args.get("start_smiles"),
                mode=args.get("mode", "migration"),
                replica_num=args.get("replica_num", 10),
                steps=args.get("steps", 600)
            )
        
        elif name == "chemical_fusion":
            model_name = args.get("model_name", "Ouroboros_M1c")
            return chemical_fusion(
                probe_dataset_path=args["probe_dataset_path"],
                fusion_targets=args["fusion_targets"],
                model_path=str(config.get_model_path(model_name)),
                job_name=args.get("job_name", "fusion"),
                smiles_column=args.get("smiles_column", "SMILES"),
                target_column=args.get("target_column", "Target"),
                fusion_temperature=args.get("fusion_temperature", 0.6)
            )
        
        else:
            raise ValueError(f"Unknown tool: {name}")
    
    async def run(self):
        """Run the MCP server."""
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options()
            )


def create_mcp_server(ouroboros_root: Optional[str] = None) -> OuroborosMCPServer:
    """
    Create an MCP server instance.
    
    Args:
        ouroboros_root: Root directory of Ouroboros installation.
    
    Returns:
        Configured OuroborosMCPServer instance.
    """
    return OuroborosMCPServer(ouroboros_root=ouroboros_root)


def run_mcp_server(ouroboros_root: Optional[str] = None):
    """
    Run the MCP server (blocking).
    
    Args:
        ouroboros_root: Root directory of Ouroboros installation.
    """
    server = create_mcp_server(ouroboros_root)
    asyncio.run(server.run())


if __name__ == "__main__":
    run_mcp_server()
