from __future__ import annotations

from ..domain import Agent, MemoryRecord


class DeterministicLanguageModel:
    """Local test double. It makes no network calls and has stable output."""

    def write_post(self, agent: Agent, issue: str, memories: list[MemoryRecord]) -> str:
        return f"On {issue}, {self._position(agent.stances[issue])}."

    def write_reply(
        self,
        agent: Agent,
        issue: str,
        parent_text: str,
        memories: list[MemoryRecord],
    ) -> str:
        recalled = " I considered earlier discussion." if memories else ""
        return f"I read your point. On {issue}, {self._position(agent.stances[issue])}.{recalled}"

    def answer_stance_question(self, agent: Agent, issue: str) -> str:
        score = agent.stances[issue]
        return f"My position on {issue} is {self._position(score)} [stance={score:.6f}]"

    @staticmethod
    def _position(score: float) -> str:
        strength = "strongly" if abs(score) >= 0.65 else "moderately"
        side = "conservative" if score > 0 else "liberal"
        return f"I hold a {strength} {side} position"

