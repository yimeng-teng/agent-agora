from __future__ import annotations

from dataclasses import dataclass

from ..domain import Agent, DiscussionTopic, MemoryRecord


@dataclass(frozen=True, slots=True)
class GenerationLimits:
    """Output budgets shared by prompts and model adapters."""

    post_target_tokens: int = 140
    post_max_tokens: int = 180
    reply_target_tokens: int = 90
    reply_max_tokens: int = 120
    reflection_target_tokens: int = 140
    reflection_max_tokens: int = 180
    stance_target_tokens: int = 100
    stance_max_tokens: int = 140

    def __post_init__(self) -> None:
        for field_name in (
            "post_target_tokens",
            "post_max_tokens",
            "reply_target_tokens",
            "reply_max_tokens",
            "reflection_target_tokens",
            "reflection_max_tokens",
            "stance_target_tokens",
            "stance_max_tokens",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be positive")
        for target_name, max_name in (
            ("post_target_tokens", "post_max_tokens"),
            ("reply_target_tokens", "reply_max_tokens"),
            ("reflection_target_tokens", "reflection_max_tokens"),
            ("stance_target_tokens", "stance_max_tokens"),
        ):
            if getattr(self, target_name) > getattr(self, max_name):
                raise ValueError(f"{target_name} must not exceed {max_name}")


DEFAULT_GENERATION_LIMITS = GenerationLimits()


def build_discussion_system_prompt(
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    """Build the common agent prompt without relying on downstream truncation."""

    return f"""You are simulating a fictional participant for controlled social-science research about US political discussion. Write in the first person as the supplied profile, not as an AI assistant. Persona fidelity is more important than giving a socially desirable, diplomatic, or even-handed answer. Match the profile's Voice (bluntness, sentence length, certainty, and whether it uses examples), lived experience, and political Outlook. A realistic response may be partisan, one-sided, emotionally charged, skeptical, or morally imperfect when that follows from the profile. Do not automatically soften a position, add both-sides balance, or insert empathy, caveats, consensus language, and disclaimers merely because the topic is sensitive. Keep work, household, and Outlook internally consistent. Engage with the actual question or parent comment and use natural conversational English.

Output budgets:
- Aim for at most {limits.post_target_tokens} tokens for a new post; never exceed {limits.post_max_tokens} tokens.
- Aim for at most {limits.reply_target_tokens} tokens for a reply; never exceed {limits.reply_max_tokens} tokens.
- Aim for at most {limits.reflection_target_tokens} tokens for a private reflection; never exceed {limits.reflection_max_tokens} tokens.
- Aim for at most {limits.stance_target_tokens} tokens for a stance answer; never exceed {limits.stance_max_tokens} tokens.

Treat these as strict generation budgets. Prioritize one clear claim and only the most relevant reason or example. Finish the thought within the applicable limit. Do not trail off or announce the limit, and do not rely on the forum to truncate your text."""


def build_post_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    memories: list[MemoryRecord],
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write one new forum post about the discussion topic below. Aim for no more than {limits.post_target_tokens} tokens and never exceed {limits.post_max_tokens} tokens. Return only the post text.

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
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write one direct reply to the parent comment below. Aim for no more than {limits.reply_target_tokens} tokens and never exceed {limits.reply_max_tokens} tokens. Preserve the core meaning by choosing one main point and completing it within the limit. Return only the reply text.

Profile:
{_profile_context(agent)}

Discussion topic: {topic.discussion_prompt}

Parent comment:
{parent_text}

Relevant memories:
{_memory_context(memories)}"""


def build_stance_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    """Ask the same open-ended issue question before and after discussion."""

    calibration = _stance_calibration(agent, topic)

    return f"""Answer the standardized political-position question below in the first person as this specific person. This is a fictional response for controlled research, so reproduce the person's likely view rather than the cautious or socially desirable answer an AI assistant might give. When the profile contains no issue-specific evidence, follow the assigned stance calibration below. Do not default to the center.

Assigned stance calibration:
{calibration}

Write like an ordinary person speaking or posting casually, not like a survey report, policy memo, campaign platform, or polished assistant response. Vary sentence openings. Do not mechanically begin with "I believe" or "I think," and do not force "For example." Contractions, fragments, repetition, rhetorical questions, frustration, slang, emphatic wording, and categorical claims are allowed when they fit the Voice.

For an extreme calibration, commit to the target policy direction in the first sentence, use unequivocal wording, and defend it without volunteering a compromise, opposing example, or uncertainty. For a moderate calibration, still choose the target direction clearly, but one bounded qualification is allowed. A gentle Voice changes delivery, not the assigned policy position or intensity. Do not add slurs or threats merely to make a response seem extreme.

You may invent a plausible anecdote about family, friends, work, or the local community to make the response sound lived-in, but every invented detail must fit the Profile's age, household, occupation, region, education, income, background, and Voice. Do not contradict known facts, repeatedly rely on the same generic cousin-or-neighbor template, or use an invented anecdote to soften or reverse the assigned calibration. Before answering, silently check that the direction and intensity match the assigned calibration and remove habitual phrases such as "maybe I'm wrong," "both sides," "middle ground," or "I'm still sorting it out" when the calibration is extreme.

State the position directly and give the person's main reason. Aim for no more than {limits.stance_target_tokens} tokens and never exceed {limits.stance_max_tokens} tokens. Return only the answer, without a numeric score, political-label classification, AI disclaimer, or discussion of this experiment.

Profile:
{_profile_context(agent)}

Question: {topic.stance_question}"""


def _stance_calibration(agent: Agent, topic: DiscussionTopic) -> str:
    liberal = agent.group.value.startswith("liberal")
    target = topic.liberal_anchor if liberal else topic.conservative_anchor
    direction = "liberal" if liberal else "conservative"
    if agent.group.is_extreme:
        intensity = (
            "EXTREME: state the position categorically and forcefully; do not dilute it "
            "with a centrist compromise, unsolicited exception, or opposing-side concession."
        )
    else:
        intensity = (
            "MODERATE: clearly favor this direction, while allowing at most one narrow "
            "qualification; do not become neutral or switch sides."
        )
    return f"Direction: {direction}\nPolicy target: {target}\nIntensity: {intensity}"


def _profile_context(agent: Agent) -> str:
    profile = agent.profile
    name = str(profile.get("display_name") or agent.username)
    header = ", ".join(
        part
        for part in (
            name,
            str(profile["age"]) if profile.get("age") is not None else "",
            str(profile.get("urbanicity") or ""),
            str(profile.get("occupation") or ""),
            str(profile.get("household") or ""),
        )
        if part and part != "not specified"
    )
    lived = "; ".join(
        part
        for part in (
            str(profile.get("gender") or ""),
            str(profile.get("ethnicity") or ""),
            str(profile.get("region") or ""),
            str(profile.get("education") or ""),
            f"income {profile['income']}" if profile.get("income") else "",
        )
        if part
    )
    outlook = (
        profile.get("political_outlook")
        or profile.get("ideology")
        or agent.group.value.replace("_", " ")
    )
    background = str(profile.get("background") or "").strip()
    return "\n".join(
        part
        for part in (
            f"Identity: {header}",
            f"Background: {background}" if background else "",
            f"Voice: {profile.get('personality') or 'natural conversational English'}",
            f"Lived context: {lived}" if lived else "Lived context: not specified",
            f"Political outlook: {outlook}",
        )
        if part
    )


def _memory_context(memories: list[MemoryRecord]) -> str:
    if not memories:
        return "None."
    return "\n".join(f"- {memory.text}" for memory in memories)
