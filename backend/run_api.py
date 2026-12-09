#!/usr/bin/env python
"""
Launch Ouroboros Agent FastAPI Server.

Usage:
    python run_api.py
    python run_api.py --port 8000
    python run_api.py --reload  # Development mode with auto-reload
"""

import argparse
import sys
from pathlib import Path

# Add Ouroboros to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(description="Ouroboros Agent API Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    parser.add_argument("--port", "-p", type=int, default=8001, help="Port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🧬 Ouroboros Agent API Server")
    print("=" * 60)
    print(f"Starting server at http://{args.host}:{args.port}")
    print(f"API Documentation: http://localhost:{args.port}/docs")
    print("Press Ctrl+C to stop")
    print("=" * 60)
    
    import uvicorn
    uvicorn.run(
        "ouroboros_agent.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
