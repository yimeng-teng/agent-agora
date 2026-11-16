from __future__ import annotations

from typing import Protocol

from ..domain import Agent, MemoryRecord


class LanguageModel(Protocol):
    def write_post(self, agent: Agent, issue: str, memories: list[MemoryRecord]) -> str: ...

    def write_reply(
        self,
        agent: Agent,
        issue: str,
        parent_text: str,
        memories: list[MemoryRecord],
    ) -> str: ...

    def answer_stance_question(self, agent: Agent, issue: str) -> str: ...

