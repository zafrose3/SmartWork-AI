"""
SmartWork AI - Central Station Server Launcher
Runs the FastAPI Backend & Web Dashboard on http://localhost:8000 (or VPS 0.0.0.0:8000).
"""

import sys
import os
import uvicorn
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description="Run SmartWork AI Central Station Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host address (0.0.0.0 for VPS / LAN access)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args()

    print("=================================================================")
    print("   🚀 SmartWork AI - Central Monitoring Station Server Running   ")
    print("=================================================================")
    print(f"   Local Dashboard:   http://localhost:{args.port}")
    print(f"   Network / VPS:     http://{args.host}:{args.port}")
    print("=================================================================\n")

    uvicorn.run("server.api:app", host=args.host, port=args.port, reload=args.reload, timeout_graceful_shutdown=2)

if __name__ == "__main__":
    main()
