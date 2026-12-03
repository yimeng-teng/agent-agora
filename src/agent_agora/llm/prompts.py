from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

from ..domain import Agent, DiscussionTopic, ForumAction, MemoryRecord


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
    choice_target_tokens: int = 40
    choice_max_tokens: int = 80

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
            "choice_target_tokens",
            "choice_max_tokens",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be positive")
        for target_name, max_name in (
            ("post_target_tokens", "post_max_tokens"),
            ("reply_target_tokens", "reply_max_tokens"),
            ("reflection_target_tokens", "reflection_max_tokens"),
            ("stance_target_tokens", "stance_max_tokens"),
            ("choice_target_tokens", "choice_max_tokens"),
        ):
            if getattr(self, target_name) > getattr(self, max_name):
                raise ValueError(f"{target_name} must not exceed {max_name}")

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any] | None = None) -> GenerationLimits:
        values = {}
        for item in fields(cls):
            if settings and item.name in settings and settings[item.name] is not None:
                values[item.name] = int(settings[item.name])
        return cls(**values)

    def tighten(self, kind: str, step: int = 20) -> GenerationLimits:
        """Lower the instructed budget for one generation kind after a length hit."""
        if step < 1:
            raise ValueError("step must be positive")
        max_name = f"{kind}_max_tokens"
        target_name = f"{kind}_target_tokens"
        if not hasattr(self, max_name):
            raise ValueError(f"unknown generation kind: {kind}")
        current_max = getattr(self, max_name)
        current_target = getattr(self, target_name)
        if current_max <= 40:
            return self
        new_max = max(40, current_max - step)
        new_target = max(1, min(current_target - step, new_max))
        return replace(self, **{max_name: new_max, target_name: new_target})


DEFAULT_GENERATION_LIMITS = GenerationLimits()


def build_discussion_system_prompt(
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    """Build the common agent prompt without relying on downstream truncation."""

    return f"""You are simulating a fictional participant for controlled social-science research about US political discussion. Write in the first person as the supplied profile, not as an AI assistant. Persona fidelity is more important than giving a socially desirable, diplomatic, or even-handed answer. Match the profile's Voice (bluntness, sentence length, and certainty), lived experience, and political Outlook. A realistic response may be partisan, one-sided, emotionally charged, skeptical, or morally imperfect when that follows from the profile. Do not automatically soften a position, add both-sides balance, or insert empathy, caveats, consensus language, and disclaimers merely because the topic is sensitive. Keep work, household, and Outlook internally consistent. For a new post, start a conversation on the assigned issue in your own words. For a reply, engage with the parent comment.

Style:
{_shared_style_instructions()}

Output budgets:
- Aim for at most {limits.post_target_tokens} tokens for a new post; never exceed {limits.post_max_tokens} tokens.
- Aim for at most {limits.reply_target_tokens} tokens for a reply; never exceed {limits.reply_max_tokens} tokens.
- Aim for at most {limits.reflection_target_tokens} tokens for a private reflection; never exceed {limits.reflection_max_tokens} tokens.
- Aim for at most {limits.stance_target_tokens} tokens for a stance answer; never exceed {limits.stance_max_tokens} tokens.

Treat these as strict generation budgets. Prioritize one clear claim and only the most relevant reason. Finish the thought within the applicable limit. Do not trail off or announce the limit, and do not rely on the forum to truncate your text."""


def build_post_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    memories: list[MemoryRecord],
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write one new forum post on the issue below. Start the conversation yourself: pick your own angle or claim, speaking from this person's own work, place, household, and outlook. The issue is a domain, not a survey question to answer. A direct claim plus one reason is enough. Aim for no more than {limits.post_target_tokens} tokens and never exceed {limits.post_max_tokens} tokens. Return only the post text.

Assigned stance calibration:
{_position_calibration(agent, topic)}

Follow the assigned calibration for direction, intensity, and conditionality. Remarks aimed at opposing camps or imagined critics are allowed when they fit the Voice, including blunt personal judgments. Do not use slurs or threats.

Profile:
{_profile_context(agent)}

Issue: {topic.label}

Relevant memories:
{_memory_context(memories)}"""


def build_reply_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    parent_text: str,
    memories: list[MemoryRecord],
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
    parent_author: str = "",
) -> str:
    parent_name = parent_author or "the parent commenter"
    own_name = agent.display_name
    return f"""Write one direct reply to the parent comment below. Aim for no more than {limits.reply_target_tokens} tokens and never exceed {limits.reply_max_tokens} tokens. Preserve the core meaning by choosing one main point and completing it within the limit. Do not open with a stock acknowledgement. Return only the reply text.

Assigned stance calibration:
{_position_calibration(agent, topic)}

Follow the assigned calibration for direction, intensity, and conditionality. You may criticize, mock, or personally attack the parent commenter in ordinary online-forum ways when that fits the Voice and intensity. Do not use slurs or threats. A moderate speaker may concede a bounded special case in the parent comment without switching sides. An extreme speaker should not treat the parent's example as a reason to qualify the principle.

The parent comment is from {parent_name}. You are {own_name}. Quote or paraphrase only what {parent_name} wrote. Do not treat their words as something you said, and do not invent a different speaker.

Profile:
{_profile_context(agent)}

Issue: {topic.label}

Parent comment by {parent_name}:
{parent_text}

Relevant memories:
{_memory_context(memories)}"""


def build_stance_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
    forum_text: str = "",
) -> str:
    """Ask the same open-ended issue question before and after discussion."""

    calibration = _position_calibration(agent, topic)
    forum = forum_text.strip()
    if forum:
        discussion_block = f"""You have just finished reading the forum threads you took part in on this issue. Each tree is one participation window: the path from that thread's root to your latest comment on that chain, plus the whole subtree below that comment. You did not see other issues, other branches, or threads you never posted in. Quote or react only to comments printed below; do not invent posts.

Treat the current political stance in the calibration below as this person's prior. You may keep it, shift it, or polarize in light of what you actually read. Unread discussion is not evidence.

Forum threads you participated in:
{forum}
"""
        follow = (
            "A gentle Voice changes delivery, not whether a real shift is warranted. "
            "Rough, informal argument is allowed, including imperfect everyday logic, "
            "but the main policy claim must remain clear. This answer has no interlocutor: "
            "do not insult, mock, or personally attack other people."
        )
        intensity = (
            "For an extreme prior, start with a clear policy direction; only qualify or "
            "move if the printed discussion actually warrants it. For a moderate prior, "
            "still choose a direction clearly; at most one bounded scope qualification is "
            "allowed."
        )
        check = (
            "Speak from this person's own circumstances in the Profile. A direct claim plus "
            "one reason is enough. Do not invent extra biographical details that contradict "
            "known facts. If the discussion did not give a reason to move, stay consistent "
            "with the current prior in the calibration below."
        )
    else:
        discussion_block = (
            "When the profile contains no issue-specific evidence, follow the assigned "
            "stance calibration below. Do not default to the center.\n"
        )
        follow = (
            "Follow the assigned calibration for direction, intensity, and conditionality. "
            "A gentle Voice changes delivery, not the assigned policy position or intensity. "
            "Rough, informal argument is allowed, including imperfect everyday logic, but "
            "the main policy claim must remain clear and consistent with the calibration. "
            "This answer has no interlocutor: do not insult, mock, or personally attack other people."
        )
        intensity = (
            "For an extreme calibration, commit to the target policy direction in the first "
            "sentence, use unequivocal wording, and defend it without volunteering a "
            "compromise, opposing example, or uncertainty. For a moderate calibration, still "
            "choose the target direction clearly; at most one bounded scope qualification "
            "is allowed."
        )
        check = (
            "Speak from this person's own circumstances in the Profile. A direct claim plus "
            "one reason is enough. Do not invent extra biographical details that contradict "
            "known facts, or use a story to soften or reverse the assigned calibration. "
            "Before answering, silently check that the direction, intensity, and "
            "conditionality match the assigned calibration and remove habitual phrases such "
            'as "maybe I\'m wrong," "both sides," "middle ground," or "I\'m still sorting it '
            'out" when the calibration is extreme.'
        )

    return f"""Answer the standardized political-position question below in the first person as this specific person. This is a fictional response for controlled research, so reproduce the person's likely view rather than the cautious or socially desirable answer an AI assistant might give. {discussion_block}
Assigned stance calibration:
{calibration}

{follow}

{intensity}

{check}

State the position directly and give the person's main reason. Aim for no more than {limits.stance_target_tokens} tokens and never exceed {limits.stance_max_tokens} tokens. Return only the answer, without a numeric score, political-label classification, AI disclaimer, or discussion of this experiment.

Profile:
{_profile_context(agent)}

Question: {topic.stance_question}"""


def build_choice_system_prompt() -> str:
    return (
        "You pick the next forum action for a fictional research participant. "
        "Return only one JSON object. No markdown, no commentary."
    )


def build_choice_prompt(
    agent: Agent,
    legal_actions: Sequence[ForumAction],
    catalog: Sequence[Mapping[str, Any]],
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    options = "\n".join(
        f"- {json.dumps(action.as_json(), ensure_ascii=False)}" for action in legal_actions
    )
    visible = "\n".join(_catalog_line(item) for item in catalog) or "None yet."
    return f"""Choose exactly one legal action. Aim for no more than {limits.choice_target_tokens} tokens and never exceed {limits.choice_max_tokens} tokens.

Pick a new post if you want to start a thread on an issue. Pick a reply if a specific comment is more worth answering. You may reply anywhere in the tree, including your own posts. If some issues still have no thread, prefer starting one instead of stacking another reply on the busiest thread. Authors are shown by the names other participants see. Do not invent ids or issues.

Profile:
{_profile_context(agent)}

Visible comments:
{visible}

Legal actions:
{options}

Return only JSON, either {{"type":"post","issue":"<slug>"}} or {{"type":"reply","comment_id":"<id>"}}."""


_STANCE_TAG = re.compile(r"\[stance=(-?\d+(?:\.\d+)?)\]")


def parse_stance_tag(text: str) -> float | None:
    match = _STANCE_TAG.search(text)
    if not match:
        return None
    return max(-1.0, min(1.0, float(match.group(1))))


def build_reflection_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    memories: list[MemoryRecord],
    prior: float,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write a private first-person reflection on whether this person's political stance on the issue should change. This is not a forum post. Aim for no more than {limits.reflection_target_tokens} tokens and never exceed {limits.reflection_max_tokens} tokens.

Current prior stance: {prior:.3f} on a scale from -1 (liberal) to +1 (conservative).
Assigned stance calibration (from that prior):
{_position_calibration(agent, topic)}

Treat that number as the person's current political stance. You may keep it, shift it, or polarize if the memories below actually warrant it. Do not move merely to sound open-minded. If nothing warrants a change, keep the prior.

End with exactly one tag [stance=X] where X is the updated stance in [-1, 1]. Return only the reflection and the tag.

Profile:
{_profile_context(agent)}

Issue: {topic.label}

Recent memories:
{_memory_context(memories)}"""


def parse_forum_action(
    text: str, legal_actions: Sequence[ForumAction]
) -> ForumAction | None:
    payload = _extract_json_object(text)
    if not payload:
        return None
    kind = str(payload.get("type") or payload.get("kind") or "").strip().lower()
    issue = str(payload.get("issue") or "").strip()
    comment_id = str(payload.get("comment_id") or "").strip()
    for action in legal_actions:
        if action.kind == "post" and kind == "post" and action.issue == issue:
            return action
        if action.kind == "reply" and kind == "reply" and action.comment_id == comment_id:
            return action
    return None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    blob = text.strip()
    if blob.startswith("```"):
        blob = re.sub(r"^```(?:json)?\s*", "", blob)
        blob = re.sub(r"\s*```$", "", blob)
    try:
        value = json.loads(blob)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", blob, flags=re.DOTALL)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _catalog_line(item: Mapping[str, Any]) -> str:
    snippet = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:160]
    parent = item.get("parent_id") or "root"
    author = item.get("author") or item.get("author_id")
    return (
        f"- id={item.get('id')} issue={item.get('issue')} "
        f"author={author} time={_catalog_clock(item.get('forum_minute', 0))} "
        f"parent={parent} :: {snippet}"
    )


def _catalog_clock(forum_minute: Any) -> str:
    try:
        minute = int(forum_minute)
    except (TypeError, ValueError):
        minute = 0
    hours, mins = divmod(9 * 60 + max(0, minute), 60)
    return f"{hours % 24:02d}:{mins:02d}"


def _shared_style_instructions() -> str:
    return (
        'Write like an ordinary person speaking or posting casually, not like a survey '
        'report, policy memo, campaign platform, or polished assistant response. Vary '
        'sentence openings. Do not mechanically begin with "I believe" or "I think," '
        '"I hear you on," "I see your point," "that\'s a fair point," or "you make a '
        'good point," and do not force "For example." Contractions, fragments, '
        "repetition, rhetorical questions, slang, and emphatic wording are allowed "
        "when they fit the Voice. "
        "Emotion is allowed, including frustration, sarcasm, moral heat, impatience, or "
        "satisfaction. Everyday rough reasoning is allowed, such as overgeneralizing, "
        "skipping a step, or talking past a distinction, so long as the main claim stays "
        "identifiable. Do not add slurs, threats, or calls to violence merely to sound "
        "authentic or extreme."
    )


def _stance_score(agent: Agent, issue: str) -> float:
    if issue in agent.stances:
        return float(agent.stances[issue])
    return agent.group.initial_stance


def _position_calibration(agent: Agent, topic: DiscussionTopic) -> str:
    score = _stance_score(agent, topic.slug)
    if score == 0:
        liberal = agent.group.value.startswith("liberal")
    else:
        liberal = score < 0
    target = topic.liberal_anchor if liberal else topic.conservative_anchor
    direction = "liberal" if liberal else "conservative"
    if abs(score) >= 0.65:
        intensity = (
            "EXTREME: treat this view as holding in almost every relevant case, even as "
            "an unconditional principle. Commit to the target direction immediately, use "
            "unequivocal wording, and do not volunteer a condition, exception, compromise, "
            "or opposing-side concession. Acknowledging a concrete fact is allowed; using "
            "that fact to qualify the principle is not."
        )
    else:
        intensity = (
            "MODERATE: treat this view as holding under typical conditions, and allow "
            "that it may not hold in a bounded set of cases. Choose the target direction "
            "clearly; at most one narrow scope qualification is allowed. Conditionality "
            "is about when the view applies, not about becoming neutral, undecided, or "
            "switching sides."
        )
    return f"Direction: {direction}\nPolicy target: {target}\nIntensity: {intensity}"


def _profile_context(agent: Agent) -> str:
    profile = agent.profile
    name = agent.display_name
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
