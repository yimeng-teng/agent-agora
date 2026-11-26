from __future__ import annotations

import json
import re
import shutil
import uuid
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from ..atomic import write_text_atomic


class ArchiveManager:
    """Write timestamped, immutable paused and completed run archives."""

    def __init__(self, output_root: Path):
        self.output_root = output_root

    @staticmethod
    def new_simulation_id() -> str:
        return uuid.uuid4().hex

    def save_paused(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        simulation_id: str,
        resumed_from: str | None = None,
    ) -> Path:
        directory = self._new_directory("paused", config)
        self._write_json(directory / "config.json", config)
        wrapper = {
            "archive": self._metadata("paused", simulation_id, resumed_from),
            "state": deepcopy(state),
        }
        self._write_json(directory / "checkpoint.json", wrapper)
        self._write_json(directory / "manifest.json", wrapper["archive"])
        return directory

    def live_directory(self, config: dict[str, Any]) -> Path:
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(config.get("name", "simulation"))).strip("_")
        seed = int(config.get("seed", 42))
        return self.output_root / "running" / f"{name or 'simulation'}_seed{seed}"

    def save_live(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        simulation_id: str,
        resumed_from: str | None = None,
    ) -> Path:
        directory = self.live_directory(config)
        directory.mkdir(parents=True, exist_ok=True)
        self._write_json(directory / "config.json", config)
        wrapper = {
            "archive": self._metadata("running", simulation_id, resumed_from),
            "state": deepcopy(state),
        }
        self._write_json(directory / "checkpoint.json", wrapper)
        self._write_json(directory / "manifest.json", wrapper["archive"])
        return directory

    def clear_live(self, config: dict[str, Any]) -> None:
        directory = self.live_directory(config)
        if directory.is_dir():
            shutil.rmtree(directory)

    def save_completed(
        self,
        config: dict[str, Any],
        result: dict[str, Any],
        simulation_id: str,
        resumed_from: str | None = None,
    ) -> Path:
        directory = self._new_directory("completed", config)
        self._write_json(directory / "config.json", config)
        self._write_json(directory / "result.json", result)
        self._write_json(
            directory / "manifest.json",
            self._metadata("completed", simulation_id, resumed_from),
        )
        return directory

    def _new_directory(self, status: str, config: dict[str, Any]) -> Path:
        timestamp = datetime.now().astimezone().strftime("%m%d_%H%M%S")
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(config.get("name", "simulation"))).strip("_")
        seed = int(config.get("seed", 42))
        base = self.output_root / status / f"{timestamp}_{name or 'simulation'}_seed{seed}"
        candidate = base
        suffix = 1
        while candidate.exists():
            candidate = base.with_name(f"{base.name}_{suffix:02d}")
            suffix += 1
        candidate.mkdir(parents=True)
        return candidate

    def _metadata(self, status: str, simulation_id: str, resumed_from: str | None) -> dict[str, Any]:
        return {
            "archive_version": 1,
            "status": status,
            "simulation_id": simulation_id,
            "archived_at": datetime.now().astimezone().isoformat(),
            "resumed_from": resumed_from,
            "output_root": str(self.output_root),
        }

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        write_text_atomic(
            path, json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        )


def resolve_checkpoint(path: Path) -> Path:
    checkpoint = path / "checkpoint.json" if path.is_dir() else path
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    return checkpoint


def output_root_from_config(config: dict[str, Any]) -> Path:
    if "output_root" in config:
        return Path(config["output_root"])
    legacy_output = Path(config.get("output", "outputs/run.json"))
    return legacy_output.parent
