from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from ..domain import Agent, Comment, DiscussionTopic, MemoryRecord, Thread
from ..llm import LanguageModel
from ..memory import MemoryService


class OpinionUpdater(Protocol):
    def update(self, agent: Agent, issue: str, encountered_stance: float) -> float: ...


class DeterministicOpinionUpdater:
    """Pilot rule standing in for memory-conditioned LLM opinion revision."""

    def update(self, agent: Agent, issue: str, encountered_stance: float) -> float:
        current = agent.stance_for(issue)
        distance = abs(encountered_stance - current)
        susceptibility = 0.05 if agent.group.is_extreme else 0.12
        direction = encountered_stance - current
        # Very distant views can produce a small contrast response.
        delta = (-0.035 * direction) if distance > 1.35 else (susceptibility * direction)
        updated = max(-1.0, min(1.0, current + delta))
        agent.stances[issue] = updated
        return updated


@dataclass(slots=True)
class DiscussionEngine:
    model: LanguageModel
    memory: MemoryService
    updater: OpinionUpdater
    rng: random.Random
    on_event: Callable[[str, dict[str, Any]], None] | None = None

    def run_issue(
        self,
        agents: list[Agent],
        topic: DiscussionTopic,
        rounds: int,
        replies_per_round: int,
    ) -> list[Thread]:
        threads: list[Thread] = []
        for round_index in range(rounds):
            threads.append(
                self.run_round(
                    agents,
                    topic,
                    round_index,
                    replies_per_round,
                    exclude_author_id=last_root_author(threads, topic.slug),
                )
            )
        return threads

    def run_round(
        self,
        agents: list[Agent],
        topic: DiscussionTopic,
        round_index: int,
        replies_per_round: int,
        *,
        exclude_author_id: str | None = None,
    ) -> Thread:
        """Run one checkpoint-safe thread."""
        issue = topic.slug
        author = self._choose_root_author(agents, exclude_author_id)
        thread_id = f"{issue}_thread_{round_index + 1:02d}"
        root_text = self.model.write_post(
            author, topic, self.memory.retrieve(author, issue, topic.discussion_prompt)
        )
        root = Comment(
            id=f"{thread_id}_root",
            thread_id=thread_id,
            author_id=author.id,
            issue=issue,
            text=root_text,
            stance=author.stance_for(issue),
        )
        thread = Thread(id=thread_id, issue=issue, root=root)
        self._remember(author, root, "authored_post")
        self._notify(
            "post",
            {"agent_id": author.id, "issue": issue, "thread_id": thread_id, "thread": thread},
        )
        available = [agent for agent in agents if agent.id != author.id]
        respondents = self.rng.sample(available, k=min(replies_per_round, len(available)))
        parent = root
        for agent in respondents:
            encountered_stance = parent.stance
            self._remember(agent, parent, "observed_comment")
            self.updater.update(agent, issue, encountered_stance)
            memories = self.memory.retrieve(agent, issue, parent.text)
            reply = Comment(
                id=f"{thread_id}_comment_{len(thread.comments) + 1:03d}",
                thread_id=thread_id,
                author_id=agent.id,
                issue=issue,
                text=self.model.write_reply(agent, topic, parent.text, memories),
                stance=agent.stance_for(issue),
                parent_id=parent.id,
            )
            thread.add(reply)
            self._remember(agent, reply, "authored_reply")
            self._notify(
                "reply",
                {
                    "agent_id": agent.id,
                    "issue": issue,
                    "thread_id": thread_id,
                    "reply_index": len(thread.comments),
                    "thread": thread,
                },
            )
            if self.memory.reflect_if_needed(agent, issue) is not None:
                self._notify("reflection", {"agent_id": agent.id, "issue": issue})
            parent = reply
        return thread

    def _choose_root_author(
        self, agents: list[Agent], exclude_author_id: str | None
    ) -> Agent:
        candidates = agents
        if exclude_author_id is not None and len(agents) > 1:
            candidates = [agent for agent in agents if agent.id != exclude_author_id]
        if not candidates:
            candidates = agents
        return self.rng.choice(candidates)

    def _notify(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)

    def _remember(self, agent: Agent, comment: Comment, kind: str) -> None:
        self.memory.add(
            MemoryRecord(
                id=f"{agent.id}_{comment.id}_{kind}",
                agent_id=agent.id,
                issue=comment.issue,
                kind=kind,
                text=comment.text,
                stance=comment.stance,
                importance=0.8 if kind == "observed_comment" else 0.6,
                metadata={"comment_id": comment.id, "author_id": comment.author_id},
            )
        )


def last_root_author(threads: list[Thread], issue: str) -> str | None:
    for thread in reversed(threads):
        if thread.issue == issue:
            return thread.root.author_id
    return None

