from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from ..discussion import DeterministicOpinionUpdater, DiscussionEngine
from ..domain import Agent, Comment, PoliticalGroup, Thread, get_topics
from ..llm import DeterministicLanguageModel, make_discussion_model
from ..measurement import classify_outcome, make_stance_scorer, measure_agent_stances
from ..memory import InMemoryMemoryService
from ..personas import PopulationFactory, make_profile_generator, resolve_cces_path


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
        profile_generation: dict[str, Any] | None = None,
        discussion_generation: dict[str, Any] | None = None,
        stance_measurement: dict[str, Any] | None = None,
        output_root: Path | None = None,
    ):
        if not issues:
            raise ValueError("at least one issue is required")
        if rounds_per_issue < 1 or replies_per_round < 1:
            raise ValueError("round and reply counts must be positive")
        self.name = name
        self.seed = seed
        self.population = population
        self.issues = issues
        self.topics = get_topics(issues)
        self.rounds_per_issue = rounds_per_issue
        self.replies_per_round = replies_per_round
        self.reflection_threshold = reflection_threshold
        self.profile_generation = dict(profile_generation or {})
        self.discussion_generation = dict(discussion_generation or {})
        self.stance_measurement = dict(stance_measurement or {})
        self.output_root = Path(output_root) if output_root is not None else None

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
            profile_generation=dict(config.get("profile_generation", {})),
            discussion_generation=dict(config.get("discussion_generation", {})),
            stance_measurement=dict(config.get("stance_measurement", {})),
            output_root=Path(config["output_root"]) if config.get("output_root") else None,
        )

    def to_config(self) -> dict[str, Any]:
        config = {
            "name": self.name,
            "seed": self.seed,
            "population": self.population,
            "issues": self.issues,
            "rounds_per_issue": self.rounds_per_issue,
            "replies_per_round": self.replies_per_round,
            "reflection_threshold": self.reflection_threshold,
            "profile_generation": self.profile_generation,
        }
        if self.discussion_generation:
            config["discussion_generation"] = self.discussion_generation
        if self.stance_measurement:
            config["stance_measurement"] = self.stance_measurement
        return config

    def run(
        self,
        *,
        checkpoint: dict[str, Any] | None = None,
        should_pause: Callable[[], bool] | None = None,
        pause_after_rounds: int | None = None,
    ) -> dict[str, Any]:
        if pause_after_rounds is not None and pause_after_rounds < 1:
            raise ValueError("pause_after_rounds must be positive")

        model = make_discussion_model(
            self.discussion_generation, experiment_seed=self.seed
        )
        scorer = make_stance_scorer(self.stance_measurement, self.topics)
        if checkpoint is None:
            rng = random.Random(self.seed)
            profile_seed = int(self.profile_generation.get("seed", self.seed))
            profile_rng = random.Random(profile_seed)
            profile_generator = make_profile_generator(self.profile_generation)
            correlation_strength = float(
                self.profile_generation.get("correlation_strength", 0.5)
            )
            agents = PopulationFactory(
                rng,
                profile_rng=profile_rng,
                profile_generator=profile_generator,
                correlation_strength=correlation_strength,
                cces_path=resolve_cces_path(self.profile_generation),
            ).create(self.population, self.issues)
            memory = InMemoryMemoryService(self.reflection_threshold)
            before = self._measure(agents, model, scorer, "before")
            all_threads: list[Thread] = []
            next_issue_index = 0
            next_round_index = 0
            completed_rounds = 0
        else:
            self._validate_checkpoint(checkpoint)
            rng = random.Random()
            rng.setstate(_tupleize(checkpoint["rng_state"]))
            agents = [_agent_from_dict(item) for item in checkpoint["agents"]]
            memory = InMemoryMemoryService.from_state(checkpoint["memory"])
            before = checkpoint["before"]
            all_threads = [_thread_from_dict(item) for item in checkpoint["threads"]]
            progress = checkpoint["progress"]
            next_issue_index = int(progress["next_issue_index"])
            next_round_index = int(progress["next_round_index"])
            completed_rounds = int(progress["completed_rounds"])
            restore_billing = getattr(model, "restore_billing", None)
            if callable(restore_billing):
                restore_billing(checkpoint.get("billing"))

        engine = DiscussionEngine(model, memory, DeterministicOpinionUpdater(), rng)
        rounds_this_invocation = 0
        for issue_index in range(next_issue_index, len(self.issues)):
            topic = self.topics[issue_index]
            issue = topic.slug
            first_round = next_round_index if issue_index == next_issue_index else 0
            for round_index in range(first_round, self.rounds_per_issue):
                all_threads.append(
                    engine.run_round(agents, topic, round_index, self.replies_per_round)
                )
                completed_rounds += 1
                rounds_this_invocation += 1
                following_issue = issue_index
                following_round = round_index + 1
                if following_round >= self.rounds_per_issue:
                    following_issue += 1
                    following_round = 0
                pause_requested = should_pause is not None and should_pause()
                pause_limit_reached = (
                    pause_after_rounds is not None
                    and rounds_this_invocation >= pause_after_rounds
                )
                if pause_requested or pause_limit_reached:
                    return self._make_checkpoint(
                        model=model,
                        rng=rng,
                        agents=agents,
                        memory=memory,
                        before=before,
                        threads=all_threads,
                        next_issue_index=following_issue,
                        next_round_index=following_round,
                        completed_rounds=completed_rounds,
                    )

        after = self._measure(agents, model, scorer, "after")

        measurements = []
        for agent in agents:
            for issue in self.issues:
                observed = [
                    record.stance
                    for record in memory.records_for(agent.id)
                    if record.issue == issue and record.kind == "observed_comment"
                ]
                before_score = float(before[agent.id][issue]["score"])
                after_score = float(after[agent.id][issue]["score"])
                encountered_mean = sum(observed) / len(observed) if observed else before_score
                outcome = classify_outcome(
                    before_score, after_score, encountered_mean
                )
                measurements.append(
                    {
                        "agent_id": agent.id,
                        "issue": issue,
                        "before": before_score,
                        "after": after_score,
                        "before_statement": before[agent.id][issue]["statement"],
                        "after_statement": after[agent.id][issue]["statement"],
                        "encountered_mean": encountered_mean,
                        "outcome": outcome.value,
                    }
                )

        outcome_counts = Counter(row["outcome"] for row in measurements)
        billing = _billing_report(model)
        return {
            "schema_version": 2,
            "experiment": {
                "name": self.name,
                "seed": self.seed,
                "population": self.population,
                "issues": self.issues,
                "topics": [asdict(topic) for topic in self.topics],
                "rounds_per_issue": self.rounds_per_issue,
                "replies_per_round": self.replies_per_round,
                "model": getattr(model, "model_name", "deterministic_fake"),
                "scorer": scorer.name,
                "stance_measurement": self.stance_measurement or {
                    "backend": "placeholder"
                },
                "discussion_generation": {
                    key: value
                    for key, value in self.discussion_generation.items()
                    if key != "api_key"
                },
                "profile_generation": {
                    **{
                        key: value
                        for key, value in self.profile_generation.items()
                        if key != "api_key"
                    },
                    "resolved_seed": int(
                        self.profile_generation.get("seed", self.seed)
                    ),
                },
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
            "billing": billing,
            "summary": {
                "outcome_counts": dict(sorted(outcome_counts.items())),
                "memory_count": sum(len(memory.records_for(agent.id)) for agent in agents),
                "reflection_count": sum(
                    record.kind == "reflection"
                    for agent in agents
                    for record in memory.records_for(agent.id)
                ),
                "billing": billing["summary"],
            },
        }

    def _make_checkpoint(
        self,
        *,
        model: Any,
        rng: random.Random,
        agents: list[Agent],
        memory: InMemoryMemoryService,
        before: dict[str, dict[str, dict[str, Any]]],
        threads: list[Thread],
        next_issue_index: int,
        next_round_index: int,
        completed_rounds: int,
    ) -> dict[str, Any]:
        return {
            "status": "paused",
            "checkpoint_version": 2,
            "runner_config": self.to_config(),
            "progress": {
                "next_issue_index": next_issue_index,
                "next_round_index": next_round_index,
                "completed_rounds": completed_rounds,
                "total_rounds": len(self.issues) * self.rounds_per_issue,
            },
            "rng_state": rng.getstate(),
            "agents": [
                {
                    "id": agent.id,
                    "username": agent.username,
                    "group": agent.group.value,
                    "profile": agent.profile,
                    "stances": agent.stances,
                }
                for agent in agents
            ],
            "before": before,
            "threads": [
                {
                    "id": thread.id,
                    "issue": thread.issue,
                    "root": asdict(thread.root),
                    "comments": [asdict(comment) for comment in thread.comments],
                }
                for thread in threads
            ],
            "memory": memory.export_state(),
            "billing": _billing_report(model),
        }

    def _validate_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if checkpoint.get("checkpoint_version") != 2:
            raise ValueError("unsupported checkpoint version")
        if checkpoint.get("runner_config") != self.to_config():
            raise ValueError("checkpoint configuration does not match the runner")

    def _measure(
        self, agents, model, scorer, phase: str
    ) -> dict[str, dict[str, dict[str, Any]]]:
        statement_model = (
            model
            if scorer.requires_generated_statement
            else DeterministicLanguageModel()
        )
        return measure_agent_stances(
            agents,
            self.topics,
            statement_model,
            scorer,
            checkpoint_csv=self._stance_checkpoint_path(phase),
        )

    def _stance_checkpoint_path(self, phase: str) -> Path | None:
        if self.output_root is None:
            return None
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", self.name).strip("_") or "experiment"
        return self.output_root / "_stance_checkpoints" / f"{name}_seed{self.seed}_{phase}.csv"


def _tupleize(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_tupleize(item) for item in value)
    return value


def _billing_report(model: Any) -> dict[str, Any]:
    report = getattr(model, "billing_report", None)
    if callable(report):
        return report()
    return {
        "currency": "USD",
        "summary": {
            "request_count": 0,
            "priced_request_count": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        },
        "requests": [],
    }


def _agent_from_dict(item: dict[str, Any]) -> Agent:
    return Agent(
        id=item["id"],
        username=item["username"],
        group=PoliticalGroup(item["group"]),
        profile=dict(item["profile"]),
        stances={issue: float(score) for issue, score in item["stances"].items()},
    )


def _comment_from_dict(item: dict[str, Any]) -> Comment:
    return Comment(
        id=item["id"],
        thread_id=item["thread_id"],
        author_id=item["author_id"],
        issue=item["issue"],
        text=item["text"],
        stance=float(item["stance"]),
        parent_id=item.get("parent_id"),
    )


def _thread_from_dict(item: dict[str, Any]) -> Thread:
    return Thread(
        id=item["id"],
        issue=item["issue"],
        root=_comment_from_dict(item["root"]),
        comments=[_comment_from_dict(comment) for comment in item["comments"]],
    )

