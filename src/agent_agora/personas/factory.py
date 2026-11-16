from __future__ import annotations

import random
from collections.abc import Mapping

from ..domain import Agent, PoliticalGroup


class PopulationFactory:
    """Creates controlled populations without depending on a profile provider."""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def create(self, counts: Mapping[str, int], issues: list[str]) -> list[Agent]:
        agents: list[Agent] = []
        for group in PoliticalGroup:
            count = int(counts.get(group.value, 0))
            if count < 0:
                raise ValueError(f"population count cannot be negative: {group.value}")
            for index in range(count):
                agent_id = f"{group.value}_{index + 1:03d}"
                jitter = self.rng.uniform(-0.04, 0.04)
                base = _clip(group.initial_stance + jitter)
                agents.append(
                    Agent(
                        id=agent_id,
                        username=agent_id,
                        group=group,
                        profile={
                            "background": "synthetic pilot profile",
                            "political_group": group.value,
                        },
                        stances={issue: base for issue in issues},
                    )
                )
        if len(agents) < 2:
            raise ValueError("an experiment requires at least two agents")
        self.rng.shuffle(agents)
        return agents


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))

