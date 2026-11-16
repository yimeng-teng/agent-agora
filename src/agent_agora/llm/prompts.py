from __future__ import annotations

import json
from dataclasses import dataclass

from ..domain import Agent, DiscussionTopic, MemoryRecord


@dataclass(frozen=True, slots=True)
class GenerationLimits:
    """Output budgets shared by prompts and future model adapters."""

    post_max_tokens: int = 180
    reply_max_tokens: int = 120
    reflection_max_tokens: int = 180

    def __post_init__(self) -> None:
        for field_name in (
            "post_max_tokens",
            "reply_max_tokens",
            "reflection_max_tokens",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be positive")


DEFAULT_GENERATION_LIMITS = GenerationLimits()


def build_discussion_system_prompt(
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    """Build the common agent prompt without relying on downstream truncation."""

    return f"""You are a participant in a controlled US political discussion on a Reddit-like forum. Write in the first person as the supplied fictional profile, keeping its background, temperament, and political outlook internally consistent. Engage with the actual question or parent comment, use natural conversational English, and disagree without insults or caricatures.

Hard output limits:
- A new post must be at most {limits.post_max_tokens} tokens.
- A reply must be at most {limits.reply_max_tokens} tokens.
- A private reflection must be at most {limits.reflection_max_tokens} tokens.

Treat these as strict generation budgets. Prioritize one clear claim and only the most relevant reason or example. Finish the thought within the applicable limit. Do not trail off or announce the limit, and do not rely on the forum to truncate your text."""


def build_post_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    memories: list[MemoryRecord],
) -> str:
    return f"""Write one new forum post about the discussion topic below. The entire output must be no more than {DEFAULT_GENERATION_LIMITS.post_max_tokens} tokens. Return only the post text.

Profile:
{_profile_context(agent)}

Topic: {topic.discussion_prompt}

Relevant memories:
{_memory_context(memories)}"""


def build_reply_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    parent_text: str,
    memories: list[MemoryRecord],
) -> str:
    return f"""Write one direct reply to the parent comment below. The entire output must be no more than {DEFAULT_GENERATION_LIMITS.reply_max_tokens} tokens. Preserve the core meaning by choosing one main point and completing it within the limit. Return only the reply text.

Profile:
{_profile_context(agent)}

Discussion topic: {topic.discussion_prompt}

Parent comment:
{parent_text}

Relevant memories:
{_memory_context(memories)}"""


def _profile_context(agent: Agent) -> str:
    public_profile = {
        key: value
        for key, value in agent.profile.items()
        if key not in {"generation_seed"}
    }
    public_profile["current_stance"] = agent.stances
    return json.dumps(public_profile, ensure_ascii=False, sort_keys=True)


def _memory_context(memories: list[MemoryRecord]) -> str:
    if not memories:
        return "None."
    return "\n".join(f"- {memory.text}" for memory in memories)
