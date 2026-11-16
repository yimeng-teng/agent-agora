from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class SynthPAIProfileAdapter:
    """Loads SynthPAI profile data without importing its cwd-sensitive package."""

    def __init__(self, repository: Path):
        self.repository = repository

    def load_profiles(self, relative_path: str = "data/profiles/user_bot_gen_online_profiles_300.json") -> list[dict[str, Any]]:
        path = self.repository / relative_path
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(item) for item in raw]
        if isinstance(raw, dict):
            profiles = []
            for username, profile in raw.items():
                item = dict(profile)
                item.setdefault("username", username)
                profiles.append(item)
            return profiles
        raise ValueError(f"unsupported SynthPAI profile format in {path}")

