#!/usr/bin/env python
"""
Launch Ouroboros Agent Web UI.

Usage:
    python run_web.py
    python run_web.py --port 8080
    python run_web.py --share  # Create public link
"""

import argparse
import sys
from pathlib import Path

# Add Ouroboros to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(description="Ouroboros Agent Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    parser.add_argument("--port", "-p", type=int, default=7860, help="Port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🧬 Ouroboros Agent Web UI")
    print("=" * 60)
    print(f"Starting server at http://{args.host}:{args.port}")
    if args.share:
        print("Creating public share link...")
    print("Press Ctrl+C to stop")
    print("=" * 60)
    
    from ouroboros_agent.web import run_web_ui
    run_web_ui(host=args.host, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
