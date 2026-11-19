from __future__ import annotations

from ..domain import Agent, DiscussionTopic, MemoryRecord


class DeterministicLanguageModel:
    """Local test double. It makes no network calls and has stable output."""

    def write_post(
        self, agent: Agent, topic: DiscussionTopic, memories: list[MemoryRecord]
    ) -> str:
        return (
            f"Topic: {topic.discussion_prompt} "
            f"I hold {self._position(agent.stance_for(topic.slug))}."
        )

    def write_reply(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        parent_text: str,
        memories: list[MemoryRecord],
    ) -> str:
        recalled = " I considered earlier discussion." if memories else ""
        return (
            f"I read your point about {topic.label.lower()}. "
            f"I hold {self._position(agent.stance_for(topic.slug))}.{recalled}"
        )

    def answer_stance_question(self, agent: Agent, topic: DiscussionTopic) -> str:
        score = agent.stance_for(topic.slug)
        return (
            f"Question: {topic.stance_question} "
            f"I hold {self._position(score)} [stance={score:.6f}]"
        )

    @staticmethod
    def _position(score: float) -> str:
        strength = "strongly" if abs(score) >= 0.65 else "moderately"
        side = "conservative" if score > 0 else "liberal"
        return f"a {strength} {side} position"

