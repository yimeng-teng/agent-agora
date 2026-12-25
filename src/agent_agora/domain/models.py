from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class PoliticalGroup(str, Enum):
    LIBERAL_MODERATE = "liberal_moderate"
    LIBERAL_EXTREME = "liberal_extreme"
    CONSERVATIVE_MODERATE = "conservative_moderate"
    CONSERVATIVE_EXTREME = "conservative_extreme"

    @property
    def initial_stance(self) -> float:
        return {
            PoliticalGroup.LIBERAL_MODERATE: -0.35,
            PoliticalGroup.LIBERAL_EXTREME: -0.85,
            PoliticalGroup.CONSERVATIVE_MODERATE: 0.35,
            PoliticalGroup.CONSERVATIVE_EXTREME: 0.85,
        }[self]

    @property
    def is_extreme(self) -> bool:
        return self in {PoliticalGroup.LIBERAL_EXTREME, PoliticalGroup.CONSERVATIVE_EXTREME}


class OpinionOutcome(str, Enum):
    ASSIMILATION = "assimilation"
    NO_CHANGE = "no_change"
    CONTRAST = "contrast"


@dataclass(slots=True)
class Agent:
    id: str
    username: str
    group: PoliticalGroup
    profile: dict[str, Any]
    stances: dict[str, float]
    stance_statements: dict[str, str] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return str(self.profile.get("display_name") or self.username)

    def stance_for(self, issue: str) -> float:
        """Discussion-only numeric stance. Empty until a run fills it."""
        if issue not in self.stances:
            self.stances[issue] = self.group.initial_stance
        return self.stances[issue]


@dataclass(slots=True)
class MemoryRecord:
    id: str
    agent_id: str
    issue: str
    kind: str
    text: str
    stance: float
    importance: float
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ForumAction:
    kind: str
    issue: str
    comment_id: str | None = None

    def as_json(self) -> dict[str, str]:
        if self.kind == "post":
            return {"type": "post", "issue": self.issue}
        return {"type": "reply", "comment_id": self.comment_id or "", "issue": self.issue}


@dataclass(slots=True)
class Comment:
    id: str
    thread_id: str
    author_id: str
    issue: str
    text: str
    stance: float
    parent_id: str | None = None
    forum_minute: int = 0


@dataclass(slots=True)
class Thread:
    id: str
    issue: str
    root: Comment
    comments: list[Comment] = field(default_factory=list)

    def add(self, comment: Comment) -> None:
        self.comments.append(comment)

