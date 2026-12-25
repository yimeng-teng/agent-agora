from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from ..discussion import DiscussionEngine, format_participation_view
from ..domain import Agent, Comment, DiscussionTopic, PoliticalGroup, Thread, get_topics
from ..llm import DeterministicLanguageModel, make_discussion_model, strip_stance_tags
from ..measurement import classify_outcome, make_stance_scorer, measure_agent_stances
from ..measurement.checkpoint import flatten_csv_text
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
        max_posts: int | None = None,
        total_writes: int | None = None,
        parallelism: int = 8,
        profile_generation: dict[str, Any] | None = None,
        discussion_generation: dict[str, Any] | None = None,
        stance_measurement: dict[str, Any] | None = None,
        output_root: Path | None = None,
    ):
        if not issues:
            raise ValueError("at least one issue is required")
        if rounds_per_issue < 1 or replies_per_round < 1:
            raise ValueError("round and reply counts must be positive")
        if parallelism < 1:
            raise ValueError("parallelism must be positive")
        self.name = name
        self.seed = seed
        self.population = population
        self.issues = issues
        self.topics = get_topics(issues)
        self.rounds_per_issue = rounds_per_issue
        self.replies_per_round = replies_per_round
        self.max_posts = (
            int(max_posts)
            if max_posts is not None
            else len(issues) * rounds_per_issue
        )
        self.total_writes = (
            int(total_writes)
            if total_writes is not None
            else self.max_posts * (1 + replies_per_round)
        )
        self.parallelism = parallelism
        if self.max_posts < 1 or self.total_writes < 1:
            raise ValueError("max_posts and total_writes must be positive")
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
            max_posts=int(config["max_posts"]) if "max_posts" in config else None,
            total_writes=int(config["total_writes"]) if "total_writes" in config else None,
            parallelism=int(config.get("parallelism", 8)),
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
            "max_posts": self.max_posts,
            "total_writes": self.total_writes,
            "parallelism": self.parallelism,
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
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if pause_after_rounds is not None and pause_after_rounds < 1:
            raise ValueError("pause_after_rounds must be positive")

        total_rounds = self.total_writes

        def emit(
            phase: str,
            message: str,
            *,
            completed_rounds: int,
            snapshot: dict[str, Any] | None = None,
            **extra: Any,
        ) -> None:
            if on_progress is None:
                return
            payload: dict[str, Any] = {
                "phase": phase,
                "message": message,
                "completed_rounds": completed_rounds,
                "total_rounds": total_rounds,
                **extra,
            }
            if snapshot is not None:
                payload["snapshot"] = snapshot
            on_progress(payload)

        model = make_discussion_model(
            self.discussion_generation, experiment_seed=self.seed
        )
        scorer = make_stance_scorer(self.stance_measurement, self.topics)
        if checkpoint is None:
            rng = random.Random(self.seed)
            agents = self._load_or_create_agents(rng)
            memory = InMemoryMemoryService(self.reflection_threshold)
            all_threads: list[Thread] = []
            next_issue_index = 0
            next_round_index = 0
            completed_rounds = 0
            emit(
                "setup",
                f"{len(agents)} agents",
                completed_rounds=0,
                snapshot=self._make_checkpoint(
                    model=model,
                    rng=rng,
                    agents=agents,
                    memory=memory,
                    before={},
                    threads=all_threads,
                    next_issue_index=0,
                    next_round_index=0,
                    completed_rounds=0,
                    status="running",
                    phase="setup",
                ),
            )
            before = self._load_or_measure_before(
                agents,
                model,
                scorer,
                on_item=lambda item: emit(
                    "before",
                    "embedding scoring"
                    if item.get("scoring")
                    else f"stance {item['done']}/{item['total']}"
                    + (
                        f" {item['agent_id']} {item['issue']}"
                        if item.get("agent_id")
                        else ""
                    ),
                    completed_rounds=0,
                    snapshot=self._make_checkpoint(
                        model=model,
                        rng=rng,
                        agents=agents,
                        memory=memory,
                        before={},
                        threads=all_threads,
                        next_issue_index=0,
                        next_round_index=0,
                        completed_rounds=0,
                        status="running",
                        phase="before",
                    ),
                ),
            )
            _apply_pretest_stances(agents, before)
            emit(
                "before",
                f"{sum(len(issues) for issues in before.values())} pretest stances",
                completed_rounds=0,
                snapshot=self._make_checkpoint(
                    model=model,
                    rng=rng,
                    agents=agents,
                    memory=memory,
                    before=before,
                    threads=all_threads,
                    next_issue_index=0,
                    next_round_index=0,
                    completed_rounds=0,
                    status="running",
                    phase="before",
                ),
            )
        else:
            self._validate_checkpoint(checkpoint)
            rng = random.Random()
            rng.setstate(_tupleize(checkpoint["rng_state"]))
            agents = [_agent_from_dict(item) for item in checkpoint["agents"]]
            memory = InMemoryMemoryService.from_state(checkpoint["memory"])
            before = checkpoint["before"]
            all_threads = [_thread_from_dict(item) for item in checkpoint["threads"]]
            progress = checkpoint["progress"]
            next_issue_index = int(progress.get("next_issue_index", 0))
            next_round_index = int(progress.get("next_round_index", 0))
            completed_rounds = int(
                progress.get("completed_writes", progress.get("completed_rounds", 0))
            )
            restore_billing = getattr(model, "restore_billing", None)
            if callable(restore_billing):
                restore_billing(checkpoint.get("billing"))
            emit(
                "discussion",
                f"resume {completed_rounds}/{total_rounds} writes",
                completed_rounds=completed_rounds,
                snapshot=self._make_checkpoint(
                    model=model,
                    rng=rng,
                    agents=agents,
                    memory=memory,
                    before=before,
                    threads=all_threads,
                    next_issue_index=next_issue_index,
                    next_round_index=next_round_index,
                    completed_rounds=completed_rounds,
                    status="running",
                    phase="discussion",
                ),
            )

        def on_discussion_event(kind: str, payload: dict[str, Any]) -> None:
            agent_id = payload.get("agent_id", "")
            issue = payload.get("issue", "")
            if kind == "post":
                message = f"post {agent_id} {issue}"
            elif kind == "reply":
                message = f"reply {payload.get('reply_index')} {agent_id} {issue}"
            else:
                message = f"{kind} {agent_id} {issue}"
            done = _write_count(all_threads)
            emit(
                "discussion",
                message,
                completed_rounds=done,
                snapshot=self._make_checkpoint(
                    model=model,
                    rng=rng,
                    agents=agents,
                    memory=memory,
                    before=before,
                    threads=all_threads,
                    next_issue_index=0,
                    next_round_index=0,
                    completed_rounds=done,
                    status="running",
                    phase="discussion",
                ),
            )

        engine = DiscussionEngine(
            model,
            memory,
            rng,
            on_event=on_discussion_event,
            score_statement=(
                (lambda text, issue: _embed_statement(scorer, text, issue))
                if hasattr(scorer, "score_many_records")
                else None
            ),
        )
        _, paused = engine.run_forum(
            agents,
            self.topics,
            max_posts=self.max_posts,
            total_writes=self.total_writes,
            parallelism=self.parallelism,
            threads=all_threads,
            should_pause=should_pause,
            pause_after_writes=pause_after_rounds,
        )
        completed_rounds = _write_count(all_threads)
        if paused:
            return self._make_checkpoint(
                model=model,
                rng=rng,
                agents=agents,
                memory=memory,
                before=before,
                threads=all_threads,
                next_issue_index=0,
                next_round_index=0,
                completed_rounds=completed_rounds,
            )

        after = self._measure(
            agents,
            model,
            scorer,
            "after",
            threads=all_threads,
            on_item=lambda item: emit(
                "after",
                "embedding scoring"
                if item.get("scoring")
                else f"stance {item['done']}/{item['total']}"
                + (
                    f" {item['agent_id']} {item['issue']}"
                    if item.get("agent_id")
                    else ""
                ),
                completed_rounds=completed_rounds,
                snapshot=self._make_checkpoint(
                    model=model,
                    rng=rng,
                    agents=agents,
                    memory=memory,
                    before=before,
                    threads=all_threads,
                    next_issue_index=len(self.issues),
                    next_round_index=0,
                    completed_rounds=completed_rounds,
                    status="running",
                    phase="after",
                ),
            ),
        )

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
                "max_posts": self.max_posts,
                "total_writes": self.total_writes,
                "parallelism": self.parallelism,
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
        status: str = "paused",
        phase: str | None = None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "checkpoint_version": 2,
            "runner_config": self.to_config(),
            "progress": {
                "next_issue_index": next_issue_index,
                "next_round_index": next_round_index,
                "completed_rounds": completed_rounds,
                "total_rounds": self.total_writes,
                "completed_writes": completed_rounds,
                "total_writes": self.total_writes,
                "phase": phase or status,
            },
            "rng_state": rng.getstate(),
            "agents": [
                {
                    "id": agent.id,
                    "username": agent.username,
                    "group": agent.group.value,
                    "profile": agent.profile,
                    "stances": agent.stances,
                    "stance_statements": agent.stance_statements,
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

    def _load_or_create_agents(self, rng: random.Random) -> list[Agent]:
        agents_file = self.profile_generation.get("agents_file")
        if agents_file:
            return _load_agents_from_file(
                _resolve_data_path(agents_file), self.population
            )
        profile_seed = int(self.profile_generation.get("seed", self.seed))
        return PopulationFactory(
            rng,
            profile_rng=random.Random(profile_seed),
            profile_generator=make_profile_generator(self.profile_generation),
            correlation_strength=float(
                self.profile_generation.get("correlation_strength", 0.5)
            ),
            cces_path=resolve_cces_path(self.profile_generation),
            generation_seed_base=self.seed,
        ).create(self.population, self.issues)

    def _load_or_measure_before(
        self,
        agents,
        model,
        scorer,
        on_item: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        before_file = self.stance_measurement.get("before_file")
        if before_file:
            return _load_before_measurements(
                _resolve_data_path(before_file), agents, self.issues
            )
        return self._measure(agents, model, scorer, "before", on_item=on_item)

    def _measure(
        self,
        agents,
        model,
        scorer,
        phase: str,
        on_item: Callable[[dict[str, Any]], None] | None = None,
        threads: list[Thread] | None = None,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        statement_model = (
            model
            if scorer.requires_generated_statement
            else DeterministicLanguageModel()
        )
        forum_text_for = None
        if threads:
            names = {agent.id: agent.display_name for agent in agents}

            def forum_text_for(agent: Agent, topic: DiscussionTopic) -> str:
                return format_participation_view(
                    threads, agent.id, names, issue=topic.slug
                )

        return measure_agent_stances(
            agents,
            self.topics,
            statement_model,
            scorer,
            checkpoint_csv=self._stance_checkpoint_path(phase),
            on_progress=on_item,
            forum_text_for=forum_text_for,
            parallelism=self.parallelism,
        )

    def _stance_checkpoint_path(self, phase: str) -> Path | None:
        if self.output_root is None:
            return None
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", self.name).strip("_") or "experiment"
        return self.output_root / "_stance_checkpoints" / f"{name}_seed{self.seed}_{phase}.csv"


def _resolve_data_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def _load_agents_from_file(path: Path, population: dict[str, int]) -> list[Agent]:
    if not path.is_file():
        raise FileNotFoundError(f"agents_file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"agents_file must be a JSON array: {path}")
    agents: list[Agent] = []
    seen: set[str] = set()
    for entry in payload:
        agent_id = str(entry["id"])
        if agent_id in seen:
            raise ValueError(f"duplicate agent id in {path}: {agent_id}")
        seen.add(agent_id)
        profile = dict(entry.get("profile") or {})
        raw_group = entry.get("group") or profile.get("political_group")
        agents.append(
            Agent(
                id=agent_id,
                username=str(entry.get("username") or agent_id),
                group=PoliticalGroup(str(raw_group)),
                profile=profile,
                stances={},
            )
        )
    expected = {
        group.value: int(population.get(group.value, 0)) for group in PoliticalGroup
    }
    actual = {group.value: 0 for group in PoliticalGroup}
    actual.update(Counter(agent.group.value for agent in agents))
    if actual != expected:
        raise ValueError(
            f"agents_file population {actual} does not match config {expected}"
        )
    return agents


def _apply_pretest_stances(
    agents: list[Agent],
    before: dict[str, dict[str, dict[str, Any]]],
) -> None:
    for agent in agents:
        for issue, row in before.get(agent.id, {}).items():
            agent.stances[issue] = float(row["score"])
            statement = strip_stance_tags(str(row.get("statement") or ""))
            if statement:
                agent.stance_statements[issue] = statement


def _load_before_measurements(
    path: Path,
    agents: list[Agent],
    issues: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"before_file not found: {path}")
    rows = _read_before_rows(path)
    measurements: dict[str, dict[str, dict[str, Any]]] = {}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        agent_id = str(row.get("id") or "").strip()
        issue = str(row.get("issue") or "").strip()
        statement = flatten_csv_text(row.get("statement"))
        raw_score = row.get("mpnet", row.get("score"))
        try:
            score = float(raw_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"before_file {path} missing calibrated score for {agent_id}/{issue}"
            ) from exc
        if not agent_id or not issue or not statement:
            raise ValueError(f"before_file {path} has an incomplete row")
        if not math.isfinite(score) or not -1.0 <= score <= 1.0:
            raise ValueError(
                f"before_file {path} score out of range for {agent_id}/{issue}: {score}"
            )
        key = (agent_id, issue)
        if key in seen:
            raise ValueError(f"before_file {path} duplicate row {agent_id}/{issue}")
        seen.add(key)
        measurements.setdefault(agent_id, {})[issue] = {
            "statement": statement,
            "score": score,
        }
    expected = {(agent.id, issue) for agent in agents for issue in issues}
    missing = sorted(expected - seen)
    if missing:
        raise ValueError(
            f"before_file {path} missing {len(missing)} rows, first: "
            f"{missing[0][0]}/{missing[0][1]}"
        )
    return {
        agent.id: {issue: measurements[agent.id][issue] for issue in issues}
        for agent in agents
    }


def _read_before_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            rows = payload.get("rows")
        else:
            rows = payload
        if not isinstance(rows, list):
            raise ValueError(f"before_file JSON must contain a rows array: {path}")
        return rows
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_count(threads: list[Thread]) -> int:
    return sum(1 + len(thread.comments) for thread in threads)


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


def _embed_statement(scorer: Any, text: str, issue: str) -> float:
    if hasattr(scorer, "score_many_records"):
        return float(scorer.score_many_records([(text, issue)])[0]["score"])
    return float(scorer.score(text, issue))


def _agent_from_dict(item: dict[str, Any]) -> Agent:
    statements = item.get("stance_statements") or {}
    return Agent(
        id=item["id"],
        username=item["username"],
        group=PoliticalGroup(item["group"]),
        profile=dict(item["profile"]),
        stances={issue: float(score) for issue, score in item["stances"].items()},
        stance_statements={
            str(issue): str(text) for issue, text in statements.items()
        },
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
        forum_minute=int(item.get("forum_minute", 0)),
    )


def _thread_from_dict(item: dict[str, Any]) -> Thread:
    return Thread(
        id=item["id"],
        issue=item["issue"],
        root=_comment_from_dict(item["root"]),
        comments=[_comment_from_dict(comment) for comment in item["comments"]],
    )

