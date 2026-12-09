#!/usr/bin/env python
"""
Ouroboros Agent CLI - Command-line interface for Ouroboros molecular modeling tools.

Usage:
    python -m ouroboros_agent.cli <command> [options]
    
Examples:
    # Validate SMILES
    python -m ouroboros_agent.cli validate CCO "c1ccccc1"
    
    # Start API server
    python -m ouroboros_agent.cli serve --port 8000
    
    # Check molecule reconstruction
    python -m ouroboros_agent.cli check "c1ccccc1"
    
    # Chemical exploration
    python -m ouroboros_agent.cli explore "c1ccccc1" --steps 100 --replicas 5
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional


def validate_smiles_cmd(args):
    """Validate SMILES strings."""
    from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles
    
    smiles_list = args.smiles
    
    if len(smiles_list) == 1:
        result = validate_smiles(smiles_list[0])
        print_result(result, args.format)
    else:
        result = batch_validate_smiles(smiles_list)
        print_result(result, args.format)


def similarity_cmd(args):
    """Calculate molecular similarity."""
    from ouroboros_agent.core.screening import calculate_similarity
    
    result = calculate_similarity(args.smiles1, args.smiles2)
    print_result(result, args.format)


def check_reconstruction_cmd(args):
    """Check molecule reconstruction quality."""
    from ouroboros_agent.core.generation import check_molecule_reconstruction
    from ouroboros_agent.config import get_config
    
    config = get_config()
    model_path = str(config.get_model_path(args.model))
    
    result = check_molecule_reconstruction(
        smiles=args.smiles,
        model_path=model_path,
        job_name=args.job_name
    )
    print_result(result, args.format)


def explore_cmd(args):
    """Chemical space exploration."""
    from ouroboros_agent.core.generation import chemical_exploration
    from ouroboros_agent.config import get_config
    
    config = get_config()
    model_path = str(config.get_model_path(args.model))
    
    # Parse properties
    properties = args.properties.split(",") if args.properties else None
    
    result = chemical_exploration(
        start_smiles=args.smiles,
        model_path=model_path,
        job_name=args.job_name,
        mode=args.mode,
        navigator_properties=properties,
        replica_num=args.replicas,
        steps=args.steps,
        temperature=args.temperature
    )
    print_result(result, args.format)


def migrate_cmd(args):
    """Chemical migration between molecules."""
    from ouroboros_agent.core.generation import chemical_migration
    from ouroboros_agent.config import get_config
    
    config = get_config()
    model_path = str(config.get_model_path(args.model))
    
    result = chemical_migration(
        ref_smiles=args.ref_smiles,
        model_path=model_path,
        job_name=args.job_name,
        start_smiles=args.start_smiles,
        mode=args.mode,
        replica_num=args.replicas,
        steps=args.steps
    )
    print_result(result, args.format)


def predict_cmd(args):
    """Predict molecular properties."""
    from ouroboros_agent.core.modeling import predict_properties
    from ouroboros_agent.config import get_config
    
    config = get_config()
    model_path = str(config.get_model_path(args.model))
    
    # Parse properties
    properties = args.properties.split(",") if args.properties else None
    
    result = predict_properties(
        model_path=model_path,
        dataset_path=args.dataset,
        smiles_column=args.smiles_column,
        properties=properties
    )
    print_result(result, args.format)


def screen_cmd(args):
    """Virtual screening."""
    from ouroboros_agent.core.screening import pharm_profiler_screening
    from ouroboros_agent.config import get_config
    
    config = get_config()
    model_path = str(config.get_model_path(args.model))
    
    result = pharm_profiler_screening(
        model_path=model_path,
        compound_library_path=args.library,
        profile_path=args.profile,
        job_name=args.job_name,
        smiles_column=args.smiles_column,
        label_column=args.label_column,
        probe_cluster=not args.no_cluster,
        flooding=args.flooding,
        keep_top=args.top
    )
    print_result(result, args.format)


def serve_cmd(args):
    """Start the API server."""
    import uvicorn
    
    print(f"Starting Ouroboros API server on http://{args.host}:{args.port}")
    print("API documentation available at http://localhost:{args.port}/docs")
    print("Press Ctrl+C to stop the server")
    
    uvicorn.run(
        "ouroboros_agent.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


def mcp_cmd(args):
    """Start the MCP server."""
    from ouroboros_agent.mcp.server import run_mcp_server
    
    print("Starting Ouroboros MCP server...")
    print("This server communicates via stdin/stdout for MCP clients.")
    
    run_mcp_server()


def web_cmd(args):
    """Start the Web UI."""
    from ouroboros_agent.web.app import run_web_ui
    
    print(f"Starting Ouroboros Web UI on http://localhost:{args.port}")
    if args.share:
        print("Creating public Gradio share link...")
    print("Press Ctrl+C to stop the server")
    
    run_web_ui(
        host=args.host,
        port=args.port,
        share=args.share
    )


def agent_cmd(args):
    """Start interactive agent."""
    import os
    
    # Determine provider
    provider = args.provider.lower()
    api_key = args.api_key or os.environ.get(f"{provider.upper()}_API_KEY")
    
    if not api_key:
        # Try common env variable names
        key_env_map = {
            "openai": "OPENAI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        env_name = key_env_map.get(provider, f"{provider.upper()}_API_KEY")
        print(f"Error: API key not provided. Set --api-key or {env_name} environment variable.")
        return
    
    if provider in ["openai", "deepseek"]:
        from ouroboros_agent.agent import create_openai_agent
        
        base_url = None
        model = args.model
        
        if provider == "deepseek":
            base_url = "https://api.deepseek.com/v1"
            model = model or "deepseek-chat"
        else:
            model = model or "gpt-4o"
        
        agent = create_openai_agent(
            api_key=api_key,
            model=model,
            base_url=base_url,
            language=args.language
        )
    elif provider == "anthropic":
        from ouroboros_agent.agent import create_anthropic_agent
        
        agent = create_anthropic_agent(
            api_key=api_key,
            model=args.model or "claude-sonnet-4-20250514",
            language=args.language
        )
    else:
        print(f"Unknown provider: {provider}")
        return
    
    print(f"\n🧬 Ouroboros Agent ({provider.upper()} - {agent.model})")
    print("=" * 50)
    print("AI-powered drug discovery assistant")
    print("Type 'quit' or 'exit' to end the session")
    print("=" * 50)
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["quit", "exit", "q"]:
                print("再见！")
                break
            
            response = agent.chat(user_input)
            print(f"\nAgent: {response}")
            
        except KeyboardInterrupt:
            print("\n再见！")
            break


def print_result(result: dict, format: str = "pretty"):
    """Print result in specified format."""
    if format == "json":
        print(json.dumps(result))
    elif format == "pretty":
        print(json.dumps(result, indent=2))
    elif format == "compact":
        # Print key-value pairs
        for key, value in result.items():
            if isinstance(value, (list, dict)):
                print(f"{key}: {json.dumps(value)}")
            else:
                print(f"{key}: {value}")


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        prog="ouroboros",
        description="Ouroboros Agent - CLI for molecular modeling tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Validate SMILES:
    ouroboros validate CCO "c1ccccc1"
    
  Calculate similarity:
    ouroboros similarity CCO CCCO
    
  Check reconstruction:
    ouroboros check "c1ccccc1"
    
  Chemical exploration:
    ouroboros explore "c1ccccc1" --steps 100 --replicas 5
    
  Start API server:
    ouroboros serve --port 8000
    
For more information, visit: https://github.com/Wang-Lin-boop/Ouroboros
"""
    )
    
    parser.add_argument(
        "--format", "-f",
        choices=["pretty", "json", "compact"],
        default="pretty",
        help="Output format (default: pretty)"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # =========================================================================
    # validate command
    # =========================================================================
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate SMILES strings",
        description="Validate one or more SMILES strings and get molecular information."
    )
    validate_parser.add_argument(
        "smiles",
        nargs="+",
        help="SMILES string(s) to validate"
    )
    validate_parser.set_defaults(func=validate_smiles_cmd)
    
    # =========================================================================
    # similarity command
    # =========================================================================
    similarity_parser = subparsers.add_parser(
        "similarity",
        help="Calculate molecular similarity",
        description="Calculate Tanimoto similarity between two molecules."
    )
    similarity_parser.add_argument("smiles1", help="First SMILES")
    similarity_parser.add_argument("smiles2", help="Second SMILES")
    similarity_parser.set_defaults(func=similarity_cmd)
    
    # =========================================================================
    # check command
    # =========================================================================
    check_parser = subparsers.add_parser(
        "check",
        help="Check molecule reconstruction",
        description="Check if Ouroboros can reconstruct a molecule from its encoding."
    )
    check_parser.add_argument("smiles", help="SMILES to check")
    check_parser.add_argument(
        "--model", "-m",
        default="Ouroboros_M1c",
        help="Model to use (default: Ouroboros_M1c)"
    )
    check_parser.add_argument(
        "--job-name", "-j",
        default="check",
        help="Job name for output (default: check)"
    )
    check_parser.set_defaults(func=check_reconstruction_cmd)
    
    # =========================================================================
    # explore command
    # =========================================================================
    explore_parser = subparsers.add_parser(
        "explore",
        help="Chemical space exploration",
        description="Explore chemical space from a starting molecule."
    )
    explore_parser.add_argument("smiles", help="Starting molecule SMILES")
    explore_parser.add_argument(
        "--model", "-m",
        default="Ouroboros_M1c",
        help="Model to use (default: Ouroboros_M1c)"
    )
    explore_parser.add_argument(
        "--mode",
        choices=["scaffold_hopping", "directional_optimization", "directional_scaffold_hopping"],
        default="scaffold_hopping",
        help="Exploration mode (default: scaffold_hopping)"
    )
    explore_parser.add_argument(
        "--properties", "-p",
        default=None,
        help="Comma-separated list of properties to optimize"
    )
    explore_parser.add_argument(
        "--replicas", "-r",
        type=int,
        default=10,
        help="Number of replicas (default: 10)"
    )
    explore_parser.add_argument(
        "--steps", "-s",
        type=int,
        default=600,
        help="Number of steps (default: 600)"
    )
    explore_parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.6,
        help="Sampling temperature (default: 0.6)"
    )
    explore_parser.add_argument(
        "--job-name", "-j",
        default="exploration",
        help="Job name for output (default: exploration)"
    )
    explore_parser.set_defaults(func=explore_cmd)
    
    # =========================================================================
    # migrate command
    # =========================================================================
    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Chemical migration",
        description="Generate molecules along a path between two molecules."
    )
    migrate_parser.add_argument("ref_smiles", help="Reference molecule SMILES")
    migrate_parser.add_argument(
        "--start", "-s",
        dest="start_smiles",
        default=None,
        help="Starting molecule SMILES (random if not specified)"
    )
    migrate_parser.add_argument(
        "--model", "-m",
        default="Ouroboros_M1c",
        help="Model to use (default: Ouroboros_M1c)"
    )
    migrate_parser.add_argument(
        "--mode",
        choices=["migration", "directional_migration"],
        default="migration",
        help="Migration mode (default: migration)"
    )
    migrate_parser.add_argument(
        "--replicas", "-r",
        type=int,
        default=10,
        help="Number of replicas (default: 10)"
    )
    migrate_parser.add_argument(
        "--steps",
        type=int,
        default=600,
        help="Number of steps (default: 600)"
    )
    migrate_parser.add_argument(
        "--job-name", "-j",
        default="migration",
        help="Job name for output (default: migration)"
    )
    migrate_parser.set_defaults(func=migrate_cmd)
    
    # =========================================================================
    # predict command
    # =========================================================================
    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict molecular properties",
        description="Predict molecular properties using trained models."
    )
    predict_parser.add_argument("dataset", help="Path to dataset CSV")
    predict_parser.add_argument(
        "--model", "-m",
        default="Ouroboros_M1c",
        help="Model to use (default: Ouroboros_M1c)"
    )
    predict_parser.add_argument(
        "--properties", "-p",
        default=None,
        help="Comma-separated list of properties to predict (all if not specified)"
    )
    predict_parser.add_argument(
        "--smiles-column",
        default="SMILES",
        help="Name of SMILES column (default: SMILES)"
    )
    predict_parser.set_defaults(func=predict_cmd)
    
    # =========================================================================
    # screen command
    # =========================================================================
    screen_parser = subparsers.add_parser(
        "screen",
        help="Virtual screening",
        description="Perform ligand-based virtual screening."
    )
    screen_parser.add_argument("library", help="Path to compound library CSV")
    screen_parser.add_argument("profile", help="Path to profile CSV")
    screen_parser.add_argument(
        "--model", "-m",
        default="Ouroboros_M1c",
        help="Model to use (default: Ouroboros_M1c)"
    )
    screen_parser.add_argument(
        "--job-name", "-j",
        default="screening",
        help="Job name for output (default: screening)"
    )
    screen_parser.add_argument(
        "--smiles-column",
        default="SMILES",
        help="Name of SMILES column (default: SMILES)"
    )
    screen_parser.add_argument(
        "--label-column",
        default="Target",
        help="Name of label column (default: Target)"
    )
    screen_parser.add_argument(
        "--no-cluster",
        action="store_true",
        help="Disable probe clustering"
    )
    screen_parser.add_argument(
        "--flooding",
        type=float,
        default=0.5,
        help="Similarity flooding threshold (default: 0.5)"
    )
    screen_parser.add_argument(
        "--top",
        type=int,
        default=1000,
        help="Number of top results to keep (default: 1000)"
    )
    screen_parser.set_defaults(func=screen_cmd)
    
    # =========================================================================
    # serve command
    # =========================================================================
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the API server",
        description="Start the FastAPI server for HTTP API access."
    )
    serve_parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    serve_parser.add_argument(
        "--port", "-p",
        type=int,
        default=8000,
        help="Port to bind to (default: 8000)"
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    serve_parser.set_defaults(func=serve_cmd)
    
    # =========================================================================
    # mcp command
    # =========================================================================
    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Start MCP server",
        description="Start the Model Context Protocol server for Claude Desktop."
    )
    mcp_parser.set_defaults(func=mcp_cmd)
    
    # =========================================================================
    # web command
    # =========================================================================
    web_parser = subparsers.add_parser(
        "web",
        help="Start Web UI",
        description="Start the Gradio web interface for easy interaction."
    )
    web_parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    web_parser.add_argument(
        "--port", "-p",
        type=int,
        default=7860,
        help="Port to bind to (default: 7860)"
    )
    web_parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link"
    )
    web_parser.set_defaults(func=web_cmd)
    
    # =========================================================================
    # agent command
    # =========================================================================
    agent_parser = subparsers.add_parser(
        "agent",
        help="Start interactive agent",
        description="Start an interactive chat session with Ouroboros Agent."
    )
    agent_parser.add_argument(
        "--provider",
        choices=["openai", "deepseek", "anthropic"],
        default="deepseek",
        help="LLM provider (default: deepseek)"
    )
    agent_parser.add_argument(
        "--api-key",
        default=None,
        help="API key (or set via environment variable)"
    )
    agent_parser.add_argument(
        "--model",
        default=None,
        help="Model name (provider-specific default if not specified)"
    )
    agent_parser.add_argument(
        "--language",
        choices=["en", "cn"],
        default="cn",
        help="System prompt language (default: cn)"
    )
    agent_parser.set_defaults(func=agent_cmd)
    
    return parser


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
