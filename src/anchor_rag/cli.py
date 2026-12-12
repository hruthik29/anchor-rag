from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="anchor-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    bench = commands.add_parser("benchmark", help="evaluate retrieval on BEIR SciFact")
    bench.add_argument("--cache", type=Path, default=Path("data"))
    bench.add_argument("--out", type=Path, default=Path("benchmarks/scifact.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("anchor_rag.api:from_env", factory=True, host=args.host, port=args.port)
    else:
        from .evaluation import benchmark

        results = benchmark(args.cache)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(results, indent=2))
