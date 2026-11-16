from __future__ import annotations

from dataclasses import dataclass


PEW_QUESTIONNAIRE_URL = (
    "https://www.pewresearch.org/wp-content/uploads/sites/20/2026/06/"
    "PP_2026.5.10_political-typology_questionnaire.pdf"
)
PEW_ABORTION_QUESTIONNAIRE_URL = (
    "https://www.pewresearch.org/wp-content/uploads/sites/20/2026/03/"
    "PP_3.12.2026_abortion_questionnaire.pdf"
)


@dataclass(frozen=True, slots=True)
class DiscussionTopic:
    slug: str
    label: str
    stance_question: str
    discussion_prompt: str
    liberal_anchor: str
    conservative_anchor: str
    source_question_id: str
    source_url: str


TOPICS: dict[str, DiscussionTopic] = {
    "government_assistance": DiscussionTopic(
        slug="government_assistance",
        label="Government assistance",
        stance_question="How much assistance should the U.S. government provide to people in need?",
        discussion_prompt="What level of government assistance to people in need would be fair and effective?",
        liberal_anchor="The U.S. government should provide more assistance to people in need.",
        conservative_anchor="The U.S. government should provide less assistance to people in need.",
        source_question_id="POORASSIST",
        source_url=PEW_QUESTIONNAIRE_URL,
    ),
    "business_regulation": DiscussionTopic(
        slug="business_regulation",
        label="Business regulation",
        stance_question="Overall, should U.S. government regulation of business be stronger or weaker?",
        discussion_prompt="When does government regulation of business help or harm society?",
        liberal_anchor="Government regulation of business generally does more good than harm.",
        conservative_anchor="Government regulation of business generally does more harm than good.",
        source_question_id="REGULATEMOD",
        source_url=PEW_QUESTIONNAIRE_URL,
    ),
    "religion_and_government": DiscussionTopic(
        slug="religion_and_government",
        label="Religion and government",
        stance_question="What role, if any, should religious values play in U.S. government policy?",
        discussion_prompt="Should U.S. government policy remain separate from religion or support religious values?",
        liberal_anchor="Religion should remain separate from U.S. government policy.",
        conservative_anchor="U.S. government policy should support religious values and beliefs.",
        source_question_id="RELIG_GOV",
        source_url=PEW_QUESTIONNAIRE_URL,
    ),
    "abortion_rights": DiscussionTopic(
        slug="abortion_rights",
        label="Abortion rights",
        stance_question="Under what circumstances should abortion be legal in the United States?",
        discussion_prompt="How should U.S. law balance access to abortion with restrictions on abortion?",
        liberal_anchor="Abortion should be legal in all or most cases.",
        conservative_anchor="Abortion should be illegal in all or most cases.",
        source_question_id="ABRTLGL",
        source_url=PEW_ABORTION_QUESTIONNAIRE_URL,
    ),
    "immigration": DiscussionTopic(
        slug="immigration",
        label="Immigration",
        stance_question="Should U.S. legal immigration increase, decrease, or remain near its current level?",
        discussion_prompt="Should the United States admit more or fewer legal immigrants, and why?",
        liberal_anchor="The United States should admit more legal immigrants.",
        conservative_anchor="The United States should admit fewer legal immigrants.",
        source_question_id="LEGALIMMIGAMT",
        source_url=PEW_QUESTIONNAIRE_URL,
    ),
    "same_sex_marriage": DiscussionTopic(
        slug="same_sex_marriage",
        label="Same-sex marriage",
        stance_question="What effect does legal recognition of same-sex marriage have on U.S. society?",
        discussion_prompt="How does legal recognition of same-sex marriage affect U.S. society?",
        liberal_anchor="Legal recognition of same-sex marriage is good for U.S. society.",
        conservative_anchor="Legal recognition of same-sex marriage is bad for U.S. society.",
        source_question_id="SOCIETY_SSM",
        source_url=PEW_QUESTIONNAIRE_URL,
    ),
}


def get_topic(slug: str) -> DiscussionTopic:
    try:
        return TOPICS[slug]
    except KeyError as error:
        available = ", ".join(TOPICS)
        raise ValueError(f"unknown discussion topic {slug!r}; choose from: {available}") from error


def get_topics(slugs: list[str]) -> list[DiscussionTopic]:
    if len(slugs) != len(set(slugs)):
        raise ValueError("discussion topics must be unique within a run")
    return [get_topic(slug) for slug in slugs]
