#!/usr/bin/env python3
"""Load MPNet once and serve encode() over HTTP for other processes."""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .stance import MpnetStanceScorer


class GpuGate:
    """One encode at a time; waiting callers run highest priority first."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy = False
        self._holder: int | None = None
        self._seq = 0
        self._waiters: list[tuple[int, int, threading.Event]] = []

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "busy": self._busy,
                "waiting": len(self._waiters),
                "holder_priority": self._holder,
            }

    def acquire(self, priority: int) -> None:
        event: threading.Event | None = None
        with self._lock:
            if not self._busy:
                self._busy = True
                self._holder = priority
                return
            event = threading.Event()
            self._seq += 1
            heapq.heappush(self._waiters, (-priority, self._seq, event))
        event.wait()
        with self._lock:
            self._holder = priority

    def release(self) -> None:
        with self._lock:
            if self._waiters:
                _, _, event = heapq.heappop(self._waiters)
                event.set()
                return
            self._busy = False
            self._holder = None

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=MpnetStanceScorer.DEFAULT_MODEL)
    parser.add_argument("--revision", default=MpnetStanceScorer.DEFAULT_REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default="models/sentence-transformers")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="allow downloading weights if they are missing",
    )
    return parser.parse_args()


def load_embedder(args: argparse.Namespace) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise SystemExit(
            "MPNet scoring requires `pip install -e '.[mpnet]'`"
        ) from error
    embedder = SentenceTransformer(
        args.model,
        device=args.device,
        cache_folder=args.cache_dir,
        revision=args.revision or None,
        local_files_only=not args.allow_download,
    )
    embedder.encode(
        ["warmup"],
        convert_to_numpy=False,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    return embedder


def make_handler(embedder: Any, meta: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    gate = GpuGate()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_error(404)
                return
            self._json(200, {"ok": True, **meta, **gate.snapshot()})

        def do_POST(self) -> None:
            if self.path != "/encode":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                texts = list(payload.get("texts") or [])
                priority = int(payload.get("priority") or 0)
                if any(not str(text).strip() for text in texts):
                    raise ValueError("cannot embed an empty statement")
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                self._json(400, {"error": str(error)})
                return
            if not texts:
                self._json(200, {"vectors": []})
                return
            gate.acquire(priority)
            try:
                encoded = embedder.encode(
                    texts,
                    convert_to_numpy=False,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
            finally:
                gate.release()
            if hasattr(encoded, "tolist"):
                encoded = encoded.tolist()
            vectors = [
                [float(value) for value in (row.tolist() if hasattr(row, "tolist") else row)]
                for row in encoded
            ]
            self._json(200, {"vectors": vectors})

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    return Handler


def main() -> int:
    args = parse_args()
    print(f"loading {args.model} on {args.device}", file=sys.stderr)
    embedder = load_embedder(args)
    meta = {"model": args.model, "device": args.device, "revision": args.revision}
    server = ThreadingHTTPServer((args.host, args.port), make_handler(embedder, meta))
    print(f"mpnet server http://{args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
