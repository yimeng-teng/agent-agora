from __future__ import annotations

import argparse
import json
import mimetypes
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..domain import get_topics


STATIC_DIR = Path(__file__).with_name("static")


class ArchiveStore:
    """Read completed and paused archives without mutating simulation data."""

    def __init__(self, output_root: Path):
        self.output_root = output_root.resolve()

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for status in ("running", "paused", "completed"):
            parent = self.output_root / status
            if not parent.is_dir():
                continue
            for directory in sorted(parent.iterdir(), reverse=True):
                if directory.is_dir():
                    summary = self._summarize(status, directory)
                    if summary is not None:
                        runs.append(summary)
        return sorted(runs, key=lambda item: item.get("archived_at", ""), reverse=True)

    def load_run(self, status: str, archive_name: str) -> dict[str, Any]:
        directory = self._archive_directory(status, archive_name)
        manifest = _read_json(directory / "manifest.json")
        config = _read_json(directory / "config.json")
        if status == "completed":
            result = _read_json(directory / "result.json")
            result["archive"] = manifest
            result["status"] = "completed"
            return result

        wrapper = _read_json(directory / "checkpoint.json")
        state = wrapper["state"]
        runner_config = state["runner_config"]
        topics = [asdict(topic) for topic in get_topics(runner_config["issues"])]
        memories = [
            record
            for records in state.get("memory", {}).get("records", {}).values()
            for record in records
        ]
        return {
            "schema_version": 2,
            "status": status,
            "archive": manifest,
            "experiment": {**runner_config, "topics": topics},
            "agents": state.get("agents", []),
            "threads": state.get("threads", []),
            "memories": memories,
            "measurements": [],
            "initial_measurements": state.get("before", {}),
            "progress": state.get("progress", {}),
            "billing": state.get("billing", {}),
            "summary": {
                "memory_count": len(memories),
                "reflection_count": sum(item.get("kind") == "reflection" for item in memories),
                "billing": state.get("billing", {}).get("summary", {}),
            },
            "config": config,
        }

    def _summarize(self, status: str, directory: Path) -> dict[str, Any] | None:
        try:
            manifest = _read_json(directory / "manifest.json")
            config = _read_json(directory / "config.json")
            if status == "completed":
                payload = _read_json(directory / "result.json")
                thread_count = len(payload.get("threads", []))
                agent_count = len(payload.get("agents", []))
                progress = None
                billing = payload.get("billing", {}).get("summary", {})
            else:
                state = _read_json(directory / "checkpoint.json")["state"]
                thread_count = len(state.get("threads", []))
                agent_count = len(state.get("agents", []))
                progress = state.get("progress")
                billing = state.get("billing", {}).get("summary", {})
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None
        return {
            "id": f"{status}/{directory.name}",
            "status": status,
            "archive_name": directory.name,
            "simulation_id": manifest.get("simulation_id"),
            "archived_at": manifest.get("archived_at"),
            "experiment_name": config.get("name", directory.name),
            "seed": config.get("seed"),
            "issues": config.get("issues", []),
            "thread_count": thread_count,
            "agent_count": agent_count,
            "progress": progress,
            "billing": billing,
        }

    def _archive_directory(self, status: str, archive_name: str) -> Path:
        if status not in {"completed", "paused", "running"}:
            raise FileNotFoundError("unknown archive status")
        if not archive_name or Path(archive_name).name != archive_name:
            raise FileNotFoundError("invalid archive name")
        directory = (self.output_root / status / archive_name).resolve()
        expected_parent = (self.output_root / status).resolve()
        if directory.parent != expected_parent or not directory.is_dir():
            raise FileNotFoundError("archive not found")
        return directory


class ViewerHandler(BaseHTTPRequestHandler):
    store: ArchiveStore

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/api/runs":
            self._send_json({"runs": self.store.list_runs()})
            return
        if path.startswith("/api/runs/"):
            parts = path.strip("/").split("/", 3)
            if len(parts) == 4:
                try:
                    self._send_json(self.store.load_run(parts[2], parts[3]))
                except FileNotFoundError as error:
                    self._send_json({"error": str(error)}, HTTPStatus.NOT_FOUND)
                return
        self._serve_static(path)

    def _serve_static(self, request_path: str) -> None:
        relative = "index.html" if request_path in {"", "/"} else request_path.lstrip("/")
        candidate = (STATIC_DIR / relative).resolve()
        if candidate.parent != STATIC_DIR.resolve() or not candidate.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content = candidate.read_bytes()
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: Any) -> None:
        return


def serve(output_root: Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    handler = type("ConfiguredViewerHandler", (ViewerHandler,), {"store": ArchiveStore(output_root)})
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Agent Agora viewer: http://{host}:{port}")
    print(f"Reading archives from: {output_root.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Browse Agent Agora posts and replies")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    serve(args.output_root, args.host, args.port)
    return 0


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
