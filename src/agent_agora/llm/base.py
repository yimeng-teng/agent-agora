from __future__ import annotations

from typing import Protocol

from ..domain import Agent, DiscussionTopic, MemoryRecord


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
    ) -> str: ...

    def answer_stance_question(self, agent: Agent, topic: DiscussionTopic) -> str: ...

