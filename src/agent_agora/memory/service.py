from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Protocol

from ..domain import Agent, MemoryRecord


class MemoryService(Protocol):
    def add(self, record: MemoryRecord) -> None: ...

    def retrieve(self, agent: Agent, issue: str, query: str, limit: int = 5) -> list[MemoryRecord]: ...

    def reflection_batch(self, agent: Agent, issue: str) -> list[MemoryRecord] | None: ...

    def mark_reflected(self, agent: Agent, issue: str) -> None: ...

    def records_for(self, agent_id: str) -> list[MemoryRecord]: ...


class InMemoryMemoryService:
    """A small memory stream with recency, importance, relevance and reflection."""

    def __init__(self, reflection_threshold: int = 5):
        if reflection_threshold < 1:
            raise ValueError("reflection_threshold must be positive")
        self.reflection_threshold = reflection_threshold
        self._records: dict[str, list[MemoryRecord]] = defaultdict(list)
        self._last_reflected_count: dict[tuple[str, str], int] = defaultdict(int)

    def add(self, record: MemoryRecord) -> None:
        self._records[record.agent_id].append(record)

    def retrieve(self, agent: Agent, issue: str, query: str, limit: int = 5) -> list[MemoryRecord]:
        candidates = [record for record in self._records[agent.id] if record.issue == issue]
        query_terms = set(query.lower().split())

        def score(item: tuple[int, MemoryRecord]) -> float:
            index, record = item
            record_terms = set(record.text.lower().split())
            relevance = len(query_terms & record_terms) / max(1, len(query_terms))
            recency = (index + 1) / max(1, len(candidates))
            return 0.5 * relevance + 0.3 * record.importance + 0.2 * recency

        ranked = sorted(enumerate(candidates), key=score, reverse=True)
        return [record for _, record in ranked[:limit]]

    def _issue_records(self, agent_id: str, issue: str) -> list[MemoryRecord]:
        return [
            record
            for record in self._records[agent_id]
            if record.issue == issue and record.kind != "reflection"
        ]

    def reflection_batch(self, agent: Agent, issue: str) -> list[MemoryRecord] | None:
        records = self._issue_records(agent.id, issue)
        if len(records) - self._last_reflected_count[(agent.id, issue)] < self.reflection_threshold:
            return None
        return records[-self.reflection_threshold :]

    def mark_reflected(self, agent: Agent, issue: str) -> None:
        self._last_reflected_count[(agent.id, issue)] = len(
            self._issue_records(agent.id, issue)
        )

    def records_for(self, agent_id: str) -> list[MemoryRecord]:
        return list(self._records[agent_id])

    def export_state(self) -> dict:
        return {
            "reflection_threshold": self.reflection_threshold,
            "records": {
                agent_id: [
                    {
                        "id": record.id,
                        "agent_id": record.agent_id,
                        "issue": record.issue,
                        "kind": record.kind,
                        "text": record.text,
                        "stance": record.stance,
                        "importance": record.importance,
                        "created_at": record.created_at.isoformat(),
                        "metadata": record.metadata,
                    }
                    for record in records
                ]
                for agent_id, records in self._records.items()
            },
            "last_reflected_count": [
                {"agent_id": agent_id, "issue": issue, "count": count}
                for (agent_id, issue), count in self._last_reflected_count.items()
            ],
        }

    @classmethod
    def from_state(cls, state: dict) -> "InMemoryMemoryService":
        service = cls(int(state["reflection_threshold"]))
        for agent_id, records in state.get("records", {}).items():
            service._records[agent_id] = [
                MemoryRecord(
                    id=item["id"],
                    agent_id=item["agent_id"],
                    issue=item["issue"],
                    kind=item["kind"],
                    text=item["text"],
                    stance=float(item["stance"]),
                    importance=float(item["importance"]),
                    created_at=datetime.fromisoformat(item["created_at"]),
                    metadata=dict(item.get("metadata", {})),
                )
                for item in records
            ]
        for item in state.get("last_reflected_count", []):
            service._last_reflected_count[(item["agent_id"], item["issue"])] = int(item["count"])
        return service

