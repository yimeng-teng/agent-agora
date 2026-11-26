from __future__ import annotations

import random
from collections.abc import Mapping

from ..domain import Agent, PoliticalGroup
from .profiles import DemographicSampler, ProfileGenerator, TemplateProfileGenerator


def assign_unique_generation_seeds(agents: list[Agent], base_seed: int) -> None:
    """Give each agent a unique sampling seed, assigned in agent-id order."""
    for index, agent in enumerate(sorted(agents, key=lambda item: item.id)):
        agent.profile["generation_seed"] = (int(base_seed) + index) & 0x7FFFFFFF


class PopulationFactory:
    """Creates controlled populations without depending on a profile provider."""

    def __init__(
        self,
        rng: random.Random,
        *,
        profile_rng: random.Random | None = None,
        profile_generator: ProfileGenerator | None = None,
        correlation_strength: float = 0.5,
        cces_path: str | None = None,
        generation_seed_base: int | None = None,
    ):
        del correlation_strength  # retained in configs for backward compatibility; unused
        self.rng = rng
        self.generation_seed_base = generation_seed_base
        self.profile_generator = profile_generator or TemplateProfileGenerator()
        self.demographics = DemographicSampler(profile_rng or rng, cces_path=cces_path)

    def create(self, counts: Mapping[str, int], issues: list[str]) -> list[Agent]:
        valid_groups = {group.value for group in PoliticalGroup}
        unknown_groups = set(counts) - valid_groups
        if unknown_groups:
            raise ValueError(
                "unknown political groups: " + ", ".join(sorted(unknown_groups))
            )
        normalized_counts = {
            group.value: int(counts.get(group.value, 0)) for group in PoliticalGroup
        }
        negative_groups = [
            group for group, count in normalized_counts.items() if count < 0
        ]
        if negative_groups:
            raise ValueError(
                "population count cannot be negative: "
                + ", ".join(negative_groups)
            )
        if sum(normalized_counts.values()) < 2:
            raise ValueError("an experiment requires at least two agents")

        del issues  # issues are answered later by LLM; profiles carry no latent scores
        agents: list[Agent] = []
        for group in PoliticalGroup:
            count = normalized_counts[group.value]
            for index in range(count):
                agent_id = f"{group.value}_{index + 1:03d}"
                constraints = self.demographics.sample(group)
                agents.append(
                    Agent(
                        id=agent_id,
                        username=agent_id,
                        group=group,
                        profile=self.profile_generator.generate(constraints),
                        stances={},
                    )
                )
        self.rng.shuffle(agents)
        base = 0 if self.generation_seed_base is None else self.generation_seed_base
        assign_unique_generation_seeds(agents, base)
        return agents

