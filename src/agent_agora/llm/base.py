from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from ..domain import Agent, DiscussionTopic, ForumAction, MemoryRecord


class LanguageModel(Protocol):
    def write_post(
        self, agent: Agent, topic: DiscussionTopic, memories: list[MemoryRecord]
    ) -> str: ...

    def write_reply(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        parent_text: str,
        memories: list[MemoryRecord],
        parent_author: str = "",
    ) -> str: ...

    def answer_stance_question(
        self, agent: Agent, topic: DiscussionTopic, forum_text: str = ""
    ) -> str: ...

    def choose_action(
        self,
        agent: Agent,
        legal_actions: Sequence[ForumAction],
        catalog: Sequence[Mapping[str, Any]],
    ) -> ForumAction | None: ...

    def write_reflection(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        memories: list[MemoryRecord],
        prior: float,
    ) -> str: ...

