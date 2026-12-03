from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..domain import Agent, Comment, DiscussionTopic, ForumAction, MemoryRecord, Thread
from ..llm import LanguageModel, parse_stance_tag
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

    def run_forum(
        self,
        agents: list[Agent],
        topics: Sequence[DiscussionTopic],
        *,
        max_posts: int,
        total_writes: int,
        parallelism: int = 8,
        threads: list[Thread] | None = None,
        should_pause: Callable[[], bool] | None = None,
        pause_after_writes: int | None = None,
    ) -> tuple[list[Thread], bool]:
        if max_posts < 1 or total_writes < 1 or parallelism < 1:
            raise ValueError("max_posts, total_writes, and parallelism must be positive")
        if pause_after_writes is not None and pause_after_writes < 1:
            raise ValueError("pause_after_writes must be positive")
        if not agents:
            raise ValueError("at least one agent is required")
        topic_by_slug = {topic.slug: topic for topic in topics}
        threads = threads if threads is not None else []
        comments = _all_comments(threads)
        writes = len(comments)
        next_minute = (max(comment.forum_minute for comment in comments) + 1) if comments else 0
        names = {agent.id: agent.display_name for agent in agents}
        writes_this = 0
        while writes < total_writes:
            remaining = total_writes - writes
            legal = self._legal_actions(
                topics, threads, max_posts, remaining, total_writes, writes
            )
            if not legal:
                break
            k = min(parallelism, remaining, len(agents))
            if pause_after_writes is not None:
                left = pause_after_writes - writes_this
                if left <= 0:
                    return threads, True
                k = min(k, left)
            actors = self.rng.sample(agents, k=k)
            catalog = _catalog(threads, names)
            choices = self._choose_parallel(actors, legal, catalog)
            planned = self._resolve_choices(
                choices, topics, threads, max_posts, remaining, total_writes, writes
            )
            if not planned:
                break
            texts = self._generate_parallel(planned, topic_by_slug, threads, names)
            for (agent, action), text in zip(planned, texts, strict=True):
                self._commit(
                    threads, agent, action, text, next_minute, topic_by_slug, names
                )
                next_minute += 1
                writes += 1
                writes_this += 1
            if should_pause is not None and should_pause():
                return threads, True
            if pause_after_writes is not None and writes_this >= pause_after_writes:
                return threads, True
        return threads, False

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
        """One isolated thread (legacy sequential scheduler)."""
        issue = topic.slug
        author = self._choose_root_author(agents, exclude_author_id)
        thread_id = f"{issue}_thread_{round_index + 1:02d}"
        names = {agent.id: agent.display_name for agent in agents}
        root_text = self.model.write_post(
            author, topic, self.memory.retrieve(author, issue, topic.label)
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
        self._remember(author, root, "authored_post", names)
        self._notify(
            "post",
            {"agent_id": author.id, "issue": issue, "thread_id": thread_id, "thread": thread},
        )
        available = [agent for agent in agents if agent.id != author.id]
        respondents = self.rng.sample(available, k=min(replies_per_round, len(available)))
        parent = root
        for agent in respondents:
            encountered_stance = parent.stance
            self._remember(agent, parent, "observed_comment", names)
            self.updater.update(agent, issue, encountered_stance)
            memories = self.memory.retrieve(agent, issue, parent.text)
            parent_author = names.get(parent.author_id, parent.author_id)
            reply = Comment(
                id=f"{thread_id}_comment_{len(thread.comments) + 1:03d}",
                thread_id=thread_id,
                author_id=agent.id,
                issue=issue,
                text=self.model.write_reply(
                    agent, topic, parent.text, memories, parent_author=parent_author
                ),
                stance=agent.stance_for(issue),
                parent_id=parent.id,
            )
            thread.add(reply)
            self._remember(agent, reply, "authored_reply", names)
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
            self._reflect(agent, topic)
            parent = reply
        return thread

    def _choose_parallel(
        self,
        actors: Sequence[Agent],
        legal: Sequence[ForumAction],
        catalog: list[dict[str, Any]],
    ) -> list[tuple[Agent, ForumAction | None]]:
        def choose(agent: Agent) -> tuple[Agent, ForumAction | None]:
            return agent, self.model.choose_action(agent, legal, catalog)

        if len(actors) == 1:
            return [choose(actors[0])]
        with ThreadPoolExecutor(max_workers=len(actors)) as pool:
            return list(pool.map(choose, actors))

    def _generate_parallel(
        self,
        planned: Sequence[tuple[Agent, ForumAction]],
        topic_by_slug: dict[str, DiscussionTopic],
        threads: list[Thread],
        names: dict[str, str],
    ) -> list[str]:
        def generate(item: tuple[Agent, ForumAction]) -> str:
            agent, action = item
            topic = topic_by_slug[action.issue]
            if action.kind == "post":
                memories = self.memory.retrieve(agent, action.issue, topic.label)
                return self.model.write_post(agent, topic, memories)
            parent = self._locate(threads, action.comment_id)[1]
            memories = self.memory.retrieve(agent, action.issue, parent.text)
            parent_author = names.get(parent.author_id, parent.author_id)
            return self.model.write_reply(
                agent, topic, parent.text, memories, parent_author=parent_author
            )

        if len(planned) == 1:
            return [generate(planned[0])]
        with ThreadPoolExecutor(max_workers=len(planned)) as pool:
            return list(pool.map(generate, planned))

    def _resolve_choices(
        self,
        choices: Sequence[tuple[Agent, ForumAction | None]],
        topics: Sequence[DiscussionTopic],
        threads: list[Thread],
        max_posts: int,
        remaining: int,
        total_writes: int,
        writes_done: int,
    ) -> list[tuple[Agent, ForumAction]]:
        reserved_posts = 0
        planned: list[tuple[Agent, ForumAction]] = []
        for agent, action in sorted(choices, key=lambda item: item[0].id):
            slots_left = remaining - len(planned)
            if slots_left <= 0:
                break
            legal = self._legal_actions(
                topics,
                threads,
                max_posts,
                slots_left,
                total_writes,
                writes_done + len(planned),
                reserved_posts=reserved_posts,
            )
            if action is None or action not in legal:
                action = self.rng.choice(legal) if legal else None
            if action is None:
                continue
            if action.kind == "post":
                reserved_posts += 1
            planned.append((agent, action))
        return planned

    def _legal_actions(
        self,
        topics: Sequence[DiscussionTopic],
        threads: list[Thread],
        max_posts: int,
        remaining_writes: int,
        total_writes: int,
        writes_done: int,
        reserved_posts: int = 0,
    ) -> list[ForumAction]:
        posts_done = len(threads) + reserved_posts
        posts_left = max(0, max_posts - posts_done)
        force_post = posts_left > 0 and (
            remaining_writes <= posts_left
            or posts_done < math.ceil((writes_done + 1) * max_posts / total_writes)
        )
        actions: list[ForumAction] = []
        if posts_left > 0:
            actions.extend(ForumAction("post", topic.slug) for topic in topics)
        if threads and not force_post:
            actions.extend(
                ForumAction("reply", comment.issue, comment.id)
                for comment in _all_comments(threads)
            )
        if not threads and reserved_posts == 0:
            return [action for action in actions if action.kind == "post"]
        if force_post:
            return [action for action in actions if action.kind == "post"]
        if posts_left == 0:
            return [action for action in actions if action.kind == "reply"]
        return actions

    def _commit(
        self,
        threads: list[Thread],
        agent: Agent,
        action: ForumAction,
        text: str,
        forum_minute: int,
        topic_by_slug: dict[str, DiscussionTopic],
        names: dict[str, str],
    ) -> None:
        if action.kind == "post":
            topic = topic_by_slug[action.issue]
            index = 1 + sum(1 for thread in threads if thread.issue == action.issue)
            thread_id = f"{action.issue}_thread_{index:02d}"
            root = Comment(
                id=f"{thread_id}_root",
                thread_id=thread_id,
                author_id=agent.id,
                issue=action.issue,
                text=text,
                stance=agent.stance_for(action.issue),
                forum_minute=forum_minute,
            )
            thread = Thread(id=thread_id, issue=action.issue, root=root)
            threads.append(thread)
            self._remember(agent, root, "authored_post", names)
            self._notify(
                "post",
                {
                    "agent_id": agent.id,
                    "issue": action.issue,
                    "thread_id": thread_id,
                    "thread": thread,
                },
            )
            return

        thread, parent = self._locate(threads, action.comment_id)
        self._remember(agent, parent, "observed_comment", names)
        self.updater.update(agent, parent.issue, parent.stance)
        reply = Comment(
            id=f"{thread.id}_c{forum_minute:04d}",
            thread_id=thread.id,
            author_id=agent.id,
            issue=parent.issue,
            text=text,
            stance=agent.stance_for(parent.issue),
            parent_id=parent.id,
            forum_minute=forum_minute,
        )
        thread.add(reply)
        self._remember(agent, reply, "authored_reply", names)
        self._notify(
            "reply",
            {
                "agent_id": agent.id,
                "issue": parent.issue,
                "thread_id": thread.id,
                "reply_index": len(thread.comments),
                "thread": thread,
            },
        )
        self._reflect(agent, topic_by_slug[parent.issue])

    def _locate(self, threads: list[Thread], comment_id: str | None) -> tuple[Thread, Comment]:
        if not comment_id:
            raise ValueError("reply is missing comment_id")
        for thread in threads:
            if thread.root.id == comment_id:
                return thread, thread.root
            for comment in thread.comments:
                if comment.id == comment_id:
                    return thread, comment
        raise KeyError(f"unknown comment: {comment_id}")

    def _choose_root_author(
        self, agents: list[Agent], exclude_author_id: str | None
    ) -> Agent:
        candidates = agents
        if exclude_author_id is not None and len(agents) > 1:
            candidates = [agent for agent in agents if agent.id != exclude_author_id]
        if not candidates:
            candidates = agents
        return self.rng.choice(candidates)

    def _reflect(self, agent: Agent, topic: DiscussionTopic) -> None:
        recent = self.memory.reflection_batch(agent, topic.slug)
        if recent is None:
            return
        prior = agent.stance_for(topic.slug)
        text = self.model.write_reflection(agent, topic, recent, prior)
        parsed = parse_stance_tag(text)
        updated = prior if parsed is None else parsed
        agent.stances[topic.slug] = updated
        self.memory.add(
            MemoryRecord(
                id=f"{agent.id}_{topic.slug}_reflection_{len(self.memory.records_for(agent.id)) + 1}",
                agent_id=agent.id,
                issue=topic.slug,
                kind="reflection",
                text=text,
                stance=updated,
                importance=1.0,
                metadata={
                    "prior": prior,
                    "evidence_ids": [record.id for record in recent],
                },
            )
        )
        self.memory.mark_reflected(agent, topic.slug)
        self._notify("reflection", {"agent_id": agent.id, "issue": topic.slug})

    def _notify(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)

    def _remember(
        self,
        agent: Agent,
        comment: Comment,
        kind: str,
        names: dict[str, str],
    ) -> None:
        speaker = names.get(comment.author_id, comment.author_id)
        if comment.author_id == agent.id:
            labeled = f"I wrote: {comment.text}"
        else:
            labeled = f"{speaker} wrote: {comment.text}"
        self.memory.add(
            MemoryRecord(
                id=f"{agent.id}_{comment.id}_{kind}",
                agent_id=agent.id,
                issue=comment.issue,
                kind=kind,
                text=labeled,
                stance=comment.stance,
                importance=0.8 if kind == "observed_comment" else 0.6,
                metadata={
                    "comment_id": comment.id,
                    "author_id": comment.author_id,
                    "author": speaker,
                },
            )
        )


def last_root_author(threads: list[Thread], issue: str) -> str | None:
    for thread in reversed(threads):
        if thread.issue == issue:
            return thread.root.author_id
    return None


def _all_comments(threads: Sequence[Thread]) -> list[Comment]:
    comments: list[Comment] = []
    for thread in threads:
        comments.append(thread.root)
        comments.extend(thread.comments)
    return comments


def _catalog(
    threads: Sequence[Thread], names: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    names = names or {}
    rows = []
    for comment in _all_comments(threads):
        rows.append(
            {
                "id": comment.id,
                "issue": comment.issue,
                "author": names.get(comment.author_id, comment.author_id),
                "author_id": comment.author_id,
                "forum_minute": comment.forum_minute,
                "parent_id": comment.parent_id,
                "text": comment.text,
            }
        )
    rows.sort(key=lambda item: (item["forum_minute"], item["id"]))
    return rows
