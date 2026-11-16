from __future__ import annotations

from pathlib import Path


class GenerativeAgentsLayout:
    """Validates the upstream tree while keeping its path hacks out of core code."""

    def __init__(self, repository: Path):
        self.repository = repository

    def associative_memory_source(self) -> Path:
        path = self.repository / "reverie/backend_server/persona/memory_structures/associative_memory.py"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

