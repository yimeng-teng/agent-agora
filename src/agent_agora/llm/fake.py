from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..domain import Agent, DiscussionTopic, ForumAction, MemoryRecord


class DeterministicLanguageModel:
    """Local test double. It makes no network calls and has stable output."""

    def write_post(
        self, agent: Agent, topic: DiscussionTopic, memories: list[MemoryRecord]
    ) -> str:
        return (
            f"Issue: {topic.label} "
            f"I hold {self._position(agent.stance_for(topic.slug))}."
        )

    def write_reply(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        parent_text: str,
        memories: list[MemoryRecord],
        parent_author: str = "",
    ) -> str:
        recalled = " I considered earlier discussion." if memories else ""
        return (
            f"I read your point about {topic.label.lower()}. "
            f"I hold {self._position(agent.stance_for(topic.slug))}.{recalled}"
        )

    def write_reply_and_update(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        prior: float,
        post_text: str,
        memories: list[MemoryRecord],
        parent_author: str = "",
    ) -> tuple[str, str]:
        note = self.update_stance(agent, topic, prior, post_text)
        reply = self.write_reply(
            agent, topic, post_text, memories, parent_author=parent_author
        )
        return reply, note

    def choose_action(
        self,
        agent: Agent,
        legal_actions: Sequence[ForumAction],
        catalog: Sequence[Mapping[str, Any]],
    ) -> ForumAction | None:
        if not legal_actions:
            return None
        replies = [action for action in legal_actions if action.kind == "reply"]
        if replies:
            return replies[0]
        return legal_actions[0]

    def update_stance(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        prior: float,
        post_text: str,
    ) -> str:
        return (
            f"I weighed the post on {topic.label.lower()}. "
            f"[stance={prior:.6f}]"
        )

    def answer_stance_question(
        self, agent: Agent, topic: DiscussionTopic, forum_text: str = ""
    ) -> str:
        score = agent.stance_for(topic.slug)
        extra = " After reading threads I joined." if forum_text.strip() else ""
        return (
            f"Question: {topic.stance_question} "
            f"I hold {self._position(score)} [stance={score:.6f}]{extra}"
        )

    @staticmethod
    def _position(score: float) -> str:
        strength = "strongly" if abs(score) >= 0.65 else "moderately"
        side = "conservative" if score > 0 else "liberal"
        return f"a {strength} {side} position"

