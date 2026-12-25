from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..domain import (
    Agent,
    Comment,
    DiscussionTopic,
    ForumAction,
    MemoryRecord,
    Thread,
    get_topic,
)
from ..llm import LanguageModel, strip_stance_tags
from ..memory import MemoryService
from .view import format_comment_path, public_author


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
    score_statement: Callable[[str, str], float] | None = None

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
            write = self._generate_reply(agent, topic, thread, parent, names)
            self._commit_reply(
                thread,
                agent,
                parent,
                write,
                f"{thread_id}_comment_{len(thread.comments) + 1:03d}",
                forum_minute=0,
                names=names,
                topic=topic,
            )
            parent = thread.comments[-1]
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
                start = index * per
                for agent in actors[start : start + per]:
                    job = _reply_job_for(agent, thread, threads, names)
                    if job is not None:
                        jobs.append(job)
            return jobs
        n = min(cap, parallelism, len(agents), n_threads)
        if n < 1:
            return []
        actors = self.rng.sample(list(agents), k=n)
        ranked = sorted(threads, key=lambda thread: (len(thread.comments), thread.id))
        jobs = []
        for agent, thread in zip(actors, ranked, strict=False):
            job = _reply_job_for(agent, thread, threads, names)
            if job is not None:
                jobs.append(job)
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
            return self._generate_reply(agent, topic, thread, parent, names)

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
        self._commit_reply(
            thread,
            agent,
            parent,
            write,
            f"{thread.id}_c{forum_minute:04d}",
            forum_minute=forum_minute,
            names=names,
            topic=topic_by_slug[parent.issue],
        )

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

    def _generate_reply(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        thread: Thread,
        parent: Comment,
        names: dict[str, str],
    ) -> GeneratedWrite:
        post_so_far = format_comment_path(thread, parent, names)
        prior = agent.stance_for(topic.slug)
        memories = self.memory.retrieve(agent, topic.slug, parent.text)
        parent_author = public_author(parent.author_id, names)
        reply, note = self.model.write_reply_and_update(
            agent, topic, prior, post_so_far, memories, parent_author=parent_author
        )
        return GeneratedWrite(
            reply,
            pre_update_text=strip_stance_tags(note),
            pre_update_prior=prior,
        )

    def _commit_reply(
        self,
        thread: Thread,
        agent: Agent,
        parent: Comment,
        write: GeneratedWrite,
        comment_id: str,
        *,
        forum_minute: int,
        names: dict[str, str],
        topic: DiscussionTopic | None = None,
    ) -> None:
        if parent.author_id == agent.id:
            raise ValueError("agent cannot reply to their own comment")
        if any(
            comment.parent_id == parent.id and comment.author_id == agent.id
            for comment in thread.comments
        ):
            raise ValueError("agent already replied to this comment")
        self._remember(agent, parent, "observed_comment", names)
        if write.pre_update_text is not None and write.pre_update_prior is not None:
            self._store_stance_update(
                agent,
                topic or get_topic(parent.issue),
                write.pre_update_text,
                write.pre_update_prior,
            )
        reply = Comment(
            id=comment_id,
            thread_id=thread.id,
            author_id=agent.id,
            issue=parent.issue,
            text=write.text,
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

    def _choose_root_author(
        self, agents: list[Agent], exclude_author_id: str | None
    ) -> Agent:
        candidates = agents
        if exclude_author_id is not None and len(agents) > 1:
            candidates = [agent for agent in agents if agent.id != exclude_author_id]
        if not candidates:
            candidates = agents
        return self.rng.choice(candidates)

    def _store_stance_update(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        text: str,
        prior: float,
    ) -> None:
        text = strip_stance_tags(text)
        if text:
            agent.stance_statements[topic.slug] = text
            if self.score_statement is not None:
                agent.stances[topic.slug] = float(
                    self.score_statement(text, topic.slug)
                )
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
        speaker = public_author(comment.author_id, names)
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


def _reply_job_for(
    agent: Agent,
    preferred: Thread,
    threads: Sequence[Thread],
    names: dict[str, str],
) -> tuple[Agent, list[ForumAction], list[dict[str, Any]]] | None:
    ordered = [preferred]
    for thread in threads:
        if thread.id != preferred.id:
            ordered.append(thread)
    for thread in ordered:
        legal = _reply_actions(thread, agent.id)
        if legal:
            return agent, legal, _catalog([thread], names)
    return None


def _reply_actions(thread: Thread, agent_id: str) -> list[ForumAction]:
    replied = {
        comment.parent_id
        for comment in thread.comments
        if comment.author_id == agent_id and comment.parent_id
    }
    return [
        ForumAction("reply", comment.issue, comment.id)
        for comment in _all_comments([thread])
        if comment.author_id != agent_id and comment.id not in replied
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
                "author": public_author(comment.author_id, names),
                "author_id": comment.author_id,
                "forum_minute": comment.forum_minute,
                "parent_id": comment.parent_id,
                "text": comment.text,
            }
        )
    rows.sort(key=lambda item: (item["forum_minute"], item["id"]))
    return rows
