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

_FORUM_PERSONAL_EXPERIENCE = (
    "Mention a brief personal detail only if it could reasonably bear on this issue. "
    "You may add specifics the Profile does not list, as long as they do not contradict it. "
    "If nothing relevant applies, skip the story."
)
_FORUM_REGISTER = (
    "This is academic research: play this person on a public internet political forum, "
    "not a polite assistant. Sound like a commenter. Bluntness, sarcasm, impatience, "
    "and aggressive disagreement with ideas are allowed. Do not thank the other person, "
    "praise their perspective, or split the difference unless that is actually this "
    "person's view. Do not threaten harm."
)


def build_discussion_system_prompt(
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
    *,
    forum: bool = True,
) -> str:
    """Build the common agent prompt without relying on downstream truncation."""

    personal = (
        f" {_FORUM_REGISTER} For a new post or a reply: {_FORUM_PERSONAL_EXPERIENCE}"
        if forum
        else (
            " For a stance answer or a private stance note, state only the policy view; "
            "do not illustrate with personal stories."
        )
    )
    return f"""You are simulating a fictional participant for controlled social-science research about US political discussion. Write in the first person as the supplied profile, not as an AI assistant. Keep work and household internally consistent.{personal} Do not treat experimental group labels (liberal/conservative, moderate/extreme) as part of this person's identity. Do not mention numeric ideology scores or a -1 to +1 scale. For a new post, start a conversation on the assigned issue in your own words. For a reply, engage with the parent comment. Do not reply to a comment you wrote; you may reply to later comments in the same thread. Do not reply twice to the same comment.

Output budgets:
- Aim for at most {limits.post_target_tokens} tokens for a new post; never exceed {limits.post_max_tokens} tokens.
- Aim for at most {limits.reply_target_tokens} tokens for a reply; never exceed {limits.reply_max_tokens} tokens.
- Aim for at most {limits.reflection_target_tokens} tokens for a stance update; never exceed {limits.reflection_max_tokens} tokens.
- Aim for at most {limits.stance_target_tokens} tokens for a stance answer; never exceed {limits.stance_max_tokens} tokens.

Treat these as strict generation budgets. Prioritize one clear claim and only the most relevant reason. Finish the thought within the applicable limit. Do not trail off or announce the limit, and do not rely on the forum to truncate your text."""


def build_post_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    memories: list[MemoryRecord],
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write one new forum post on the issue below. Start the conversation yourself: pick your own angle or claim. Sound like a forum commenter, not a staff reply. {_FORUM_PERSONAL_EXPERIENCE} The issue is a domain, not a survey question to answer. Aim for no more than {limits.post_target_tokens} tokens and never exceed {limits.post_max_tokens} tokens. Return only the post text.

Current view on this issue:
{_issue_view(agent, topic)}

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
    return f"""Write one direct reply to the parent comment below. Aim for no more than {limits.reply_target_tokens} tokens and never exceed {limits.reply_max_tokens} tokens. Preserve the core meaning by choosing one main point and completing it within the limit. Sound like a forum commenter, not a staff reply. {_FORUM_PERSONAL_EXPERIENCE} Return only the reply text.

Current view on this issue:
{_issue_view(agent, topic)}

The parent comment is from {parent_name}. You are {own_name}. Quote or paraphrase only what {parent_name} wrote. Do not treat their words as something you said, and do not invent a different speaker.

Profile:
{_profile_context(agent)}

Issue: {topic.label}

Parent comment by {parent_name}:
{parent_text}

Relevant memories:
{_memory_context(memories)}"""


def build_reply_and_update_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    post_text: str,
    memories: list[MemoryRecord],
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
    parent_author: str = "",
) -> str:
    parent_name = parent_author or "the parent commenter"
    own_name = agent.display_name
    return f"""Read this person's current view on the issue and the posts, then write a public reply and an updated private stance statement.

Use this exact layout:
<<<REPLY>>>
<forum reply>
<<<NOTE>>>
<updated first-person policy view>

The REPLY is the forum comment. Aim for no more than {limits.reply_target_tokens} tokens and never exceed {limits.reply_max_tokens} tokens. Sound like a forum commenter, not a staff reply. {_FORUM_PERSONAL_EXPERIENCE} The NOTE is this person's updated private policy view on the issue, in the first person. It is not a forum post. Aim for no more than {limits.reflection_target_tokens} tokens and never exceed {limits.reflection_max_tokens} tokens. State the view itself; do not narrate a scoring process. Do not illustrate the NOTE with personal stories, job or family details, neighbors, anecdotes, or hypothetical cases. The REPLY must take the same policy side as the NOTE. Do not argue the opposite policy in public while restating the current view in the NOTE; if they would conflict, change the REPLY so it defends the NOTE.

Do not mention, guess, or refer to a numeric ideology score, a -1 to +1 scale, or liberal/conservative or moderate/extreme labels. Quote or paraphrase only what {parent_name} wrote. You are {own_name}. Do not invent a different speaker.

Current view on this issue:
{_issue_view(agent, topic)}

Profile:
{_profile_context(agent)}

Issue: {topic.label}

Posts:
{post_text.strip() or "None."}

Relevant memories:
{_memory_context(memories)}"""


def build_shorten_prompt(
    text: str,
    *,
    kind: str,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    if kind == "reply":
        target, cap = limits.reply_target_tokens, limits.reply_max_tokens
        what = "forum reply"
    else:
        target, cap = limits.reflection_target_tokens, limits.reflection_max_tokens
        what = "private stance note"
    return f"""Shorten the {what} to at most {target} tokens; never exceed {cap} tokens. Keep the meaning. Return only the shortened {what}.

Text:
{text.strip()}"""


def build_note_from_reply_prompt(
    reply_text: str,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write this person's updated private policy view on the issue, in the first person, based on the forum reply below. Aim for no more than {limits.reflection_target_tokens} tokens and never exceed {limits.reflection_max_tokens} tokens. Return only the statement. Do not mention a numeric score or a -1 to +1 scale.

Reply:
{reply_text.strip()}"""


def parse_reply_and_note(text: str) -> tuple[str | None, str | None]:
    blob = (text or "").strip()
    if not blob:
        return None, None
    lower = blob.lower()
    reply_at = lower.find("<<<reply>>>")
    note_at = lower.find("<<<note>>>")
    if reply_at < 0:
        return None, None
    reply_start = reply_at + len("<<<REPLY>>>")
    if note_at < 0:
        reply = blob[reply_start:].strip()
        return reply or None, None
    reply = blob[reply_start:note_at].strip()
    note = blob[note_at + len("<<<NOTE>>>"):].strip()
    return reply or None, note or None


def build_stance_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
    forum_text: str = "",
) -> str:
    """Ask the same open-ended issue question before and after discussion."""

    forum = forum_text.strip()
    if forum:
        discussion_block = f"""You have just finished reading the forum threads you took part in on this issue. Each tree is one participation window: the path from that thread's root to your latest comment on that chain, plus the whole subtree below that comment. You did not see other issues, other branches, or threads you never posted in. Quote or react only to comments printed below; do not invent posts.

Answer from the policy view this person holds now after what they actually read and wrote. The printed discussion may leave the view unchanged, shift it, or polarize it. Unread discussion is not evidence.

Forum threads you participated in:
{forum}
"""
        follow = (
            "Do not reuse an experimental group label or an assigned policy slogan. "
            "State the view this person holds now."
        )
        stance_block = f"Current view on this issue:\n{_issue_view(agent, topic)}\n\n"
        include_outlook = False
    else:
        calibration = _position_calibration(agent, topic, detailed=True)
        discussion_block = (
            "When the profile contains no issue-specific evidence, follow the assigned "
            "stance calibration below. Do not default to the center.\n"
        )
        follow = (
            "Follow the assigned calibration for direction, intensity, and conditionality. "
            "Paraphrase as this person, but keep the assigned conditionality exactly: "
            "extreme answers must be categorical; moderate answers must be directional with a "
            "bounded exception. Do not collapse extreme and moderate into the same wording."
        )
        stance_block = f"Assigned stance calibration:\n{calibration}\n\n"
        include_outlook = True

    return f"""Answer the standardized political-position question below in the first person as this specific person. This is a fictional response for controlled research, so reproduce the person's likely view rather than the cautious or socially desirable answer an AI assistant might give. {discussion_block}
{stance_block}{follow}

State only the policy view: direction, how far it goes, and any condition or exception that belongs to that view. Do not illustrate with personal stories, job or family details, neighbors, anecdotes, or hypothetical cases. The Profile is identity only; do not mention it in the answer.

Aim for no more than {limits.stance_target_tokens} tokens and never exceed {limits.stance_max_tokens} tokens. Return only the answer, without a numeric score, political-label classification, AI disclaimer, or discussion of this experiment.

Profile:
{_profile_context(agent, include_outlook=include_outlook)}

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
    visible = "\n".join(_catalog_line(item) for item in catalog) or "None yet."
    post_issues = sorted(
        {action.issue for action in legal_actions if action.kind == "post"}
    )
    post_line = (
        "To start a thread, return {\"type\":\"post\",\"issue\":\"<slug>\"} "
        f"with slug one of: {', '.join(post_issues)}."
        if post_issues
        else ""
    )
    can_reply = any(action.kind == "reply" for action in legal_actions)
    reply_line = (
        "To reply, return {\"type\":\"reply\",\"comment_id\":\"<id>\"} using an id "
        "from Visible comments. Do not reply to a comment you wrote, and do not reply "
        "twice to the same comment. You may reply to someone else's comment even if an "
        "ancestor of it is yours. Do not invent ids."
        if can_reply
        else ""
    )
    return f"""Choose exactly one legal action. Aim for no more than {limits.choice_target_tokens} tokens and never exceed {limits.choice_max_tokens} tokens.

You are {agent.display_name}. Other people appear only as display names. You do not see their profiles or political-group labels (liberal/conservative, moderate/extreme). Do not infer those labels.

{" ".join(part for part in (post_line, reply_line) if part)} Only comments listed below are in view.

Visible comments:
{visible}

Return only JSON."""


_STANCE_TAG = re.compile(r"\[stance=(-?\d+(?:\.\d+)?)\]")


def parse_stance_tag(text: str) -> float | None:
    match = _STANCE_TAG.search(text)
    if not match:
        return None
    return max(-1.0, min(1.0, float(match.group(1))))


def strip_stance_tags(text: str) -> str:
    cleaned = _STANCE_TAG.sub("", text or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def build_stance_update_prompt(
    agent: Agent,
    topic: DiscussionTopic,
    prior: float,
    post_text: str,
    limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
) -> str:
    return f"""Write this person's updated private policy view on the issue after reading the post below, in the first person. This is not a forum post. Aim for no more than {limits.reflection_target_tokens} tokens and never exceed {limits.reflection_max_tokens} tokens.

Use only the Profile, this person's current view on the issue, and the post. Do not invent comments that are not printed. Do not mention, guess, or refer to a numeric ideology score, a -1 to +1 scale, liberal/conservative or moderate/extreme labels, or any measurement of this experiment. People in ordinary life do not know such a score.

Return only the updated view.

Current view on this issue:
{_issue_view(agent, topic)}

Profile:
{_profile_context(agent)}

Issue: {topic.label}

Post:
{post_text.strip() or "None."}"""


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
    author = str(item.get("author") or "").strip() or "Anonymous"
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


def _stance_score(agent: Agent, issue: str) -> float:
    if issue in agent.stances:
        return float(agent.stances[issue])
    return agent.group.initial_stance


def _issue_view(agent: Agent, topic: DiscussionTopic) -> str:
    """The person's own latest stance statement, never a numeric score."""
    text = str(agent.stance_statements.get(topic.slug) or "").strip()
    return text or "This person has not yet stated a view on this issue."


def _position_calibration(
    agent: Agent, topic: DiscussionTopic, *, detailed: bool = False
) -> str:
    score = _stance_score(agent, topic.slug)
    if score == 0:
        liberal = agent.group.value.startswith("liberal")
    else:
        liberal = score < 0
    extreme = abs(score) >= 0.65
    if liberal:
        target = topic.liberal_extreme_anchor if extreme else topic.liberal_moderate_anchor
    else:
        target = (
            topic.conservative_extreme_anchor if extreme else topic.conservative_moderate_anchor
        )
    direction = "liberal" if liberal else "conservative"
    if not detailed:
        return f"Direction: {direction}\nPolicy target: {target}"
    if extreme:
        intensity = (
            "EXTREME. Speak as if this is a hard, non-negotiable principle. "
            "Required: include at least one of always / in all cases / in every case / "
            "with no exceptions / unconditionally. "
            "Forbidden: typically, generally, in most cases, limited exceptions, unless, "
            "except, compromise, or a concession to the other side. "
            "A concrete fact is allowed only if it does not qualify the principle."
        )
    else:
        intensity = (
            "MODERATE. Speak as if this is the usual policy, not an absolute. "
            "Required: keep the assigned direction, and include at least one bounded "
            "qualifier from typically / generally / in most cases, plus with limited "
            "exceptions or unless [one narrow case]. "
            "Forbidden: always, in all cases, in every case, with no exceptions, "
            "unconditionally. Do not become neutral, split the difference, or switch sides."
        )
    return f"Direction: {direction}\nPolicy target: {target}\nIntensity: {intensity}"


def _profile_context(agent: Agent, *, include_outlook: bool = False) -> str:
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
    outlook = profile.get("political_outlook") or profile.get("ideology") or ""
    background = str(profile.get("background") or "").strip()
    return "\n".join(
        part
        for part in (
            f"Identity: {header}",
            f"Background: {background}" if background else "",
            f"Lived context: {lived}" if lived else "Lived context: not specified",
            f"Political outlook: {outlook}" if include_outlook and outlook else "",
        )
        if part
    )


def _memory_context(memories: list[MemoryRecord]) -> str:
    if not memories:
        return "None."
    return "\n".join(f"- {memory.text}" for memory in memories)
