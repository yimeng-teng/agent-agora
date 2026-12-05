from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..domain import Agent, DiscussionTopic
from .checkpoint import flatten_csv_text, load_ordered_csv_prefix, write_csv_atomic

STATEMENT_FIELDS = ("id", "issue", "statement")


def measure_agent_stances(
    agents: Sequence[Agent],
    topics: Sequence[DiscussionTopic],
    model: Any,
    scorer: Any,
    *,
    checkpoint_csv: Path | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    forum_text_for: Callable[[Agent, DiscussionTopic], str] | None = None,
    parallelism: int = 1,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Generate stance statements (resumable) then batch-score them."""
    if parallelism < 1:
        raise ValueError("parallelism must be positive")
    expected = [(agent.id, topic.slug) for agent in agents for topic in topics]
    cached = load_ordered_csv_prefix(
        checkpoint_csv, expected, accept=_accept_statement_row
    )
    statements = {
        (str(row["id"]), str(row["issue"])): flatten_csv_text(row["statement"])
        for row in cached
    }
    rows = _contiguous_statement_rows(expected, statements)
    if checkpoint_csv is not None and checkpoint_csv.exists():
        write_csv_atomic(checkpoint_csv, STATEMENT_FIELDS, rows)
    if on_progress is not None and rows:
        on_progress({"done": len(rows), "total": len(expected), "cached": True})

    pending = [
        (agent, topic)
        for agent in agents
        for topic in topics
        if (agent.id, topic.slug) not in statements
    ]

    def generate(agent: Agent, topic: DiscussionTopic) -> tuple[str, str, str]:
        forum_text = forum_text_for(agent, topic) if forum_text_for is not None else ""
        statement = flatten_csv_text(
            model.answer_stance_question(agent, topic, forum_text=forum_text)
        )
        return agent.id, topic.slug, statement

    def commit(agent_id: str, issue: str, statement: str) -> list[dict]:
        statements[(agent_id, issue)] = statement
        updated = _contiguous_statement_rows(expected, statements)
        if checkpoint_csv is not None:
            write_csv_atomic(checkpoint_csv, STATEMENT_FIELDS, updated)
        if on_progress is not None:
            on_progress(
                {
                    "done": len(updated),
                    "total": len(expected),
                    "agent_id": agent_id,
                    "issue": issue,
                }
            )
        return updated

    if parallelism == 1 or len(pending) <= 1:
        for agent, topic in pending:
            commit(*generate(agent, topic))
    else:
        lock = threading.Lock()
        workers = min(parallelism, len(pending))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(generate, agent, topic) for agent, topic in pending]
            for future in as_completed(futures):
                agent_id, issue, statement = future.result()
                with lock:
                    commit(agent_id, issue, statement)
    rows = _contiguous_statement_rows(expected, statements)

    if on_progress is not None:
        on_progress({"done": len(expected), "total": len(expected), "scoring": True})

    pending = [
        (agent.id, topic.slug, statements[(agent.id, topic.slug)])
        for agent in agents
        for topic in topics
    ]
    items = [(statement, issue) for _, issue, statement in pending]
    if hasattr(scorer, "score_many_records"):
        records = scorer.score_many_records(items)
    else:
        records = [
            {"score": score} for score in scorer.score_many(items)
        ]
    measurements: dict[str, dict[str, dict[str, Any]]] = {}
    for (agent_id, issue, statement), record in zip(pending, records, strict=True):
        measurements.setdefault(agent_id, {})[issue] = {
            "statement": statement,
            **record,
            "score": record["score"],
        }
    return measurements


def _contiguous_statement_rows(
    expected: Sequence[tuple[str, str]],
    statements: dict[tuple[str, str], str],
) -> list[dict]:
    rows: list[dict] = []
    for agent_id, issue in expected:
        key = (agent_id, issue)
        if key not in statements:
            break
        rows.append({"id": agent_id, "issue": issue, "statement": statements[key]})
    return rows


def _accept_statement_row(row: dict, agent_id: str, issue: str) -> bool:
    return (
        row.get("id") == agent_id
        and row.get("issue") == issue
        and bool(str(row.get("statement") or "").strip())
    )
