from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..domain import Agent, Comment, DiscussionTopic, ForumAction, MemoryRecord, Thread
from ..llm import LanguageModel, parse_stance_tag
from ..memory import MemoryService
from .view import format_comment_path


@dataclass(slots=True)
class GeneratedWrite:
    text: str
    pre_update_text: str | None = None
    pre_update_prior: float | None = None


@dataclass(slots=True)
class DiscussionEngine:
    model: LanguageModel
    memory: MemoryService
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
        """Open up to max_posts threads, then discuss them in parallel.

        Each batch assigns disjoint agents to threads. An agent only sees the
        thread they were assigned; they never see other threads. Reply counts
        per agent and per thread need not be equal.
        """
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
            pause_left = None
            if pause_after_writes is not None:
                pause_left = pause_after_writes - writes_this
                if pause_left <= 0:
                    return threads, True
            jobs = self._next_jobs(
                agents,
                topics,
                threads,
                max_posts=max_posts,
                remaining=remaining,
                parallelism=parallelism,
                names=names,
                pause_left=pause_left,
            )
            if not jobs:
                break
            choices = self._choose_jobs(jobs)
            planned = self._resolve_jobs(choices, jobs, remaining)
            if not planned:
                break
            generated = self._generate_parallel(planned, topic_by_slug, threads, names)
            for (agent, action), write in zip(planned, generated, strict=True):
                self._commit(
                    threads,
                    agent,
                    action,
                    write,
                    next_minute,
                    topic_by_slug,
                    names,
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
            self._remember(agent, parent, "observed_comment", names)
            post_so_far = format_comment_path(thread, parent, names)
            self._revise_stance(agent, topic, post_so_far)
            memories = self.memory.retrieve(agent, issue, parent.text)
            parent_author = names.get(parent.author_id, parent.author_id)
            reply = Comment(
                id=f"{thread_id}_comment_{len(thread.comments) + 1:03d}",
                thread_id=thread_id,
                author_id=agent.id,
                issue=issue,
                text=self.model.write_reply(
                    agent, topic, post_so_far, memories, parent_author=parent_author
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
            self._revise_stance(agent, topic, format_comment_path(thread, reply, names))
            parent = reply
        return thread

    def _next_jobs(
        self,
        agents: Sequence[Agent],
        topics: Sequence[DiscussionTopic],
        threads: Sequence[Thread],
        *,
        max_posts: int,
        remaining: int,
        parallelism: int,
        names: dict[str, str],
        pause_left: int | None,
    ) -> list[tuple[Agent, list[ForumAction], list[dict[str, Any]]]]:
        cap = remaining if pause_left is None else min(remaining, pause_left)
        if cap < 1 or not topics:
            return []
        if len(threads) < max_posts:
            return self._post_jobs(agents, topics, threads, max_posts, cap, parallelism)
        return self._reply_jobs(agents, threads, cap, parallelism, names)

    def _post_jobs(
        self,
        agents: Sequence[Agent],
        topics: Sequence[DiscussionTopic],
        threads: Sequence[Thread],
        max_posts: int,
        cap: int,
        parallelism: int,
    ) -> list[tuple[Agent, list[ForumAction], list[dict[str, Any]]]]:
        need = min(max_posts - len(threads), cap, parallelism, len(agents))
        if need < 1:
            return []
        actors = self.rng.sample(list(agents), k=need)
        jobs = []
        for offset, agent in enumerate(actors):
            issue = topics[(len(threads) + offset) % len(topics)].slug
            jobs.append((agent, [ForumAction("post", issue)], []))
        return jobs

    def _reply_jobs(
        self,
        agents: Sequence[Agent],
        threads: Sequence[Thread],
        cap: int,
        parallelism: int,
        names: dict[str, str],
    ) -> list[tuple[Agent, list[ForumAction], list[dict[str, Any]]]]:
        n_threads = len(threads)
        if n_threads < 1:
            return []
        per = min(parallelism // n_threads, len(agents) // n_threads, cap // n_threads)
        if per >= 1:
            actors = self.rng.sample(list(agents), k=n_threads * per)
            jobs = []
            for index, thread in enumerate(threads):
                legal = _reply_actions(thread)
                catalog = _catalog([thread], names)
                start = index * per
                for agent in actors[start : start + per]:
                    jobs.append((agent, legal, catalog))
            return jobs
        n = min(cap, parallelism, len(agents), n_threads)
        if n < 1:
            return []
        actors = self.rng.sample(list(agents), k=n)
        ranked = sorted(threads, key=lambda thread: (len(thread.comments), thread.id))
        jobs = []
        for agent, thread in zip(actors, ranked, strict=False):
            jobs.append((agent, _reply_actions(thread), _catalog([thread], names)))
        return jobs

    def _choose_jobs(
        self,
        jobs: Sequence[tuple[Agent, list[ForumAction], list[dict[str, Any]]]],
    ) -> list[tuple[Agent, ForumAction | None]]:
        def choose(
            job: tuple[Agent, list[ForumAction], list[dict[str, Any]]],
        ) -> tuple[Agent, ForumAction | None]:
            agent, legal, catalog = job
            if not legal:
                return agent, None
            if len(legal) == 1:
                return agent, legal[0]
            return agent, self.model.choose_action(agent, legal, catalog)

        if len(jobs) == 1:
            return [choose(jobs[0])]
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            return list(pool.map(choose, jobs))

    def _generate_parallel(
        self,
        planned: Sequence[tuple[Agent, ForumAction]],
        topic_by_slug: dict[str, DiscussionTopic],
        threads: list[Thread],
        names: dict[str, str],
    ) -> list[GeneratedWrite]:
        def generate(item: tuple[Agent, ForumAction]) -> GeneratedWrite:
            agent, action = item
            topic = topic_by_slug[action.issue]
            if action.kind == "post":
                memories = self.memory.retrieve(agent, action.issue, topic.label)
                return GeneratedWrite(self.model.write_post(agent, topic, memories))
            thread, parent = self._locate(threads, action.comment_id)
            post_so_far = format_comment_path(thread, parent, names)
            prior = agent.stance_for(topic.slug)
            pre_text = self.model.update_stance(agent, topic, prior, post_so_far)
            parsed = parse_stance_tag(pre_text)
            agent.stances[topic.slug] = prior if parsed is None else parsed
            memories = self.memory.retrieve(agent, action.issue, parent.text)
            parent_author = names.get(parent.author_id, parent.author_id)
            return GeneratedWrite(
                self.model.write_reply(
                    agent, topic, post_so_far, memories, parent_author=parent_author
                ),
                pre_update_text=pre_text,
                pre_update_prior=prior,
            )

        if len(planned) == 1:
            return [generate(planned[0])]
        with ThreadPoolExecutor(max_workers=len(planned)) as pool:
            return list(pool.map(generate, planned))

    def _resolve_jobs(
        self,
        choices: Sequence[tuple[Agent, ForumAction | None]],
        jobs: Sequence[tuple[Agent, list[ForumAction], list[dict[str, Any]]]],
        remaining: int,
    ) -> list[tuple[Agent, ForumAction]]:
        planned: list[tuple[Agent, ForumAction]] = []
        for (agent, action), (_, legal, _) in zip(choices, jobs, strict=True):
            if len(planned) >= remaining:
                break
            if action is None or action not in legal:
                action = self.rng.choice(legal) if legal else None
            if action is None:
                continue
            planned.append((agent, action))
        return planned

    def _commit(
        self,
        threads: list[Thread],
        agent: Agent,
        action: ForumAction,
        write: GeneratedWrite,
        forum_minute: int,
        topic_by_slug: dict[str, DiscussionTopic],
        names: dict[str, str],
    ) -> None:
        text = write.text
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
        topic = topic_by_slug[parent.issue]
        self._remember(agent, parent, "observed_comment", names)
        if write.pre_update_text is not None and write.pre_update_prior is not None:
            self._store_stance_update(
                agent, topic, write.pre_update_text, write.pre_update_prior
            )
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
        self._revise_stance(agent, topic, format_comment_path(thread, reply, names))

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

    def _revise_stance(
        self, agent: Agent, topic: DiscussionTopic, post_text: str
    ) -> None:
        prior = agent.stance_for(topic.slug)
        text = self.model.update_stance(agent, topic, prior, post_text)
        parsed = parse_stance_tag(text)
        agent.stances[topic.slug] = prior if parsed is None else parsed
        self._store_stance_update(agent, topic, text, prior)

    def _store_stance_update(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        text: str,
        prior: float,
    ) -> None:
        updated = agent.stance_for(topic.slug)
        self.memory.add(
            MemoryRecord(
                id=f"{agent.id}_{topic.slug}_reflection_{len(self.memory.records_for(agent.id)) + 1}",
                agent_id=agent.id,
                issue=topic.slug,
                kind="reflection",
                text=text,
                stance=updated,
                importance=1.0,
                metadata={"prior": prior},
            )
        )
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


def _reply_actions(thread: Thread) -> list[ForumAction]:
    return [
        ForumAction("reply", comment.issue, comment.id)
        for comment in _all_comments([thread])
    ]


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
