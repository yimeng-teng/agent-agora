from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict
from typing import Any

from ..discussion import DeterministicOpinionUpdater, DiscussionEngine
from ..llm import DeterministicLanguageModel
from ..measurement import EmbeddedScorePlaceholder, classify_outcome
from ..memory import InMemoryMemoryService
from ..personas import PopulationFactory


class ExperimentRunner:
    def __init__(
        self,
        *,
        name: str,
        seed: int,
        population: dict[str, int],
        issues: list[str],
        rounds_per_issue: int,
        replies_per_round: int,
        reflection_threshold: int,
    ):
        if not issues:
            raise ValueError("at least one issue is required")
        if rounds_per_issue < 1 or replies_per_round < 1:
            raise ValueError("round and reply counts must be positive")
        self.name = name
        self.seed = seed
        self.population = population
        self.issues = issues
        self.rounds_per_issue = rounds_per_issue
        self.replies_per_round = replies_per_round
        self.reflection_threshold = reflection_threshold

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ExperimentRunner":
        return cls(
            name=str(config.get("name", "experiment")),
            seed=int(config.get("seed", 42)),
            population=dict(config["population"]),
            issues=list(config["issues"]),
            rounds_per_issue=int(config.get("rounds_per_issue", 1)),
            replies_per_round=int(config.get("replies_per_round", 3)),
            reflection_threshold=int(config.get("reflection_threshold", 5)),
        )

    def run(self) -> dict[str, Any]:
        rng = random.Random(self.seed)
        agents = PopulationFactory(rng).create(self.population, self.issues)
        model = DeterministicLanguageModel()
        scorer = EmbeddedScorePlaceholder()
        memory = InMemoryMemoryService(self.reflection_threshold)
        engine = DiscussionEngine(model, memory, DeterministicOpinionUpdater(), rng)

        before = self._measure(agents, model, scorer)
        all_threads = []
        for issue in self.issues:
            all_threads.extend(
                engine.run_issue(
                    agents,
                    issue,
                    self.rounds_per_issue,
                    self.replies_per_round,
                )
            )
        after = self._measure(agents, model, scorer)

        measurements = []
        for agent in agents:
            for issue in self.issues:
                observed = [
                    record.stance
                    for record in memory.records_for(agent.id)
                    if record.issue == issue and record.kind == "observed_comment"
                ]
                encountered_mean = sum(observed) / len(observed) if observed else before[agent.id][issue]
                outcome = classify_outcome(
                    before[agent.id][issue], after[agent.id][issue], encountered_mean
                )
                measurements.append(
                    {
                        "agent_id": agent.id,
                        "issue": issue,
                        "before": before[agent.id][issue],
                        "after": after[agent.id][issue],
                        "encountered_mean": encountered_mean,
                        "outcome": outcome.value,
                    }
                )

        outcome_counts = Counter(row["outcome"] for row in measurements)
        return {
            "schema_version": 1,
            "experiment": {
                "name": self.name,
                "seed": self.seed,
                "population": self.population,
                "issues": self.issues,
                "rounds_per_issue": self.rounds_per_issue,
                "replies_per_round": self.replies_per_round,
                "model": "deterministic_fake",
                "scorer": "embedded_score_placeholder",
            },
            "agents": [
                {
                    "id": agent.id,
                    "username": agent.username,
                    "group": agent.group.value,
                    "profile": agent.profile,
                }
                for agent in agents
            ],
            "threads": [
                {
                    "id": thread.id,
                    "issue": thread.issue,
                    "root": asdict(thread.root),
                    "comments": [asdict(comment) for comment in thread.comments],
                }
                for thread in all_threads
            ],
            "memories": [
                {
                    "id": record.id,
                    "agent_id": record.agent_id,
                    "issue": record.issue,
                    "kind": record.kind,
                    "text": record.text,
                    "stance": record.stance,
                    "importance": record.importance,
                    "metadata": record.metadata,
                }
                for agent in agents
                for record in memory.records_for(agent.id)
            ],
            "measurements": measurements,
            "summary": {
                "outcome_counts": dict(sorted(outcome_counts.items())),
                "memory_count": sum(len(memory.records_for(agent.id)) for agent in agents),
                "reflection_count": sum(
                    record.kind == "reflection"
                    for agent in agents
                    for record in memory.records_for(agent.id)
                ),
            },
        }

    def _measure(self, agents, model, scorer) -> dict[str, dict[str, float]]:
        return {
            agent.id: {
                issue: scorer.score(model.answer_stance_question(agent, issue), issue)
                for issue in self.issues
            }
            for agent in agents
        }

