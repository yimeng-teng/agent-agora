import json
import os
import random
import re
import ssl
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from agent_agora.discussion import (
    DiscussionEngine,
    format_comment_path,
    format_participation_view,
    participation_foci,
    visible_comment_ids,
)
from agent_agora.experiments import ArchiveManager
from agent_agora.experiments import ExperimentRunner
from agent_agora.memory import InMemoryMemoryService
from agent_agora.environment import load_env_file
from agent_agora.measurement import MpnetStanceScorer, classify_outcome
from agent_agora.domain import (
    EXPERIMENT_ISSUES,
    Comment,
    ForumAction,
    OpinionOutcome,
    PoliticalGroup,
    Thread,
    TOPICS,
    get_topic,
)
from agent_agora.llm import (
    CompletionResponse,
    CompletionTokenLimitError,
    DEFAULT_GENERATION_LIMITS,
    DeterministicLanguageModel,
    GenerationLimits,
    OpenAICompatibleChatCompletion,
    PromptedDiscussionModel,
    TransientCompletionError,
    build_choice_prompt,
    build_discussion_system_prompt,
    build_post_prompt,
    build_reply_and_update_prompt,
    build_stance_update_prompt,
    build_reply_prompt,
    build_stance_prompt,
    parse_reply_and_note,
    parse_stance_tag,
    strip_stance_tags,
    complete_with_retries,
    make_discussion_model,
)
from agent_agora.measurement import measure_agent_stances
from agent_agora.personas import (
    PopulationFactory,
    TemplateProfileGenerator,
    UniqueNameAssigner,
    make_profile_generator,
)
from agent_agora.personas.cces_sampling import _respondent_from_row
from agent_agora.personas.cces_completeness import (
    analyze_csv,
    parse_required,
    write_complete_rows,
)
from agent_agora.personas.names import surnames_for
from agent_agora.web import ArchiveStore


CCES_FIXTURE = str(Path(__file__).with_name("fixtures") / "ces25_mini.csv")


def _population_factory(**kwargs) -> PopulationFactory:
    kwargs.setdefault("cces_path", CCES_FIXTURE)
    return PopulationFactory(**kwargs)


class PopulationTests(unittest.TestCase):
    def test_population_counts_and_stances(self):
        agents = _population_factory(rng=random.Random(7)).create(
            {"liberal_moderate": 2, "conservative_extreme": 1}, ["immigration"]
        )
        self.assertEqual(len(agents), 3)
        self.assertTrue(all(agent.stances == {} for agent in agents))
        caseids = [agent.profile["caseid"] for agent in agents]
        self.assertEqual(len(caseids), len(set(caseids)))
        self.assertTrue(all(agent.profile["nationality"] == "United States" for agent in agents))
        self.assertTrue(all("ideo5" in agent.profile for agent in agents))
        self.assertTrue(
            all(
                {
                    "ethnicity",
                    "gender",
                    "age",
                    "income",
                    "education",
                    "urbanicity",
                    "occupation",
                    "household",
                    "political_group",
                }
                <= set(agent.profile)
                for agent in agents
            )
        )
        self.assertTrue(all(agent.profile["occupation"] != "not specified" for agent in agents))
        self.assertTrue(all("personality" not in agent.profile for agent in agents))
        self.assertTrue(all("agreeableness" not in agent.profile for agent in agents))
        self.assertTrue(all("expressiveness" not in agent.profile for agent in agents))
        self.assertTrue(all("certainty" not in agent.profile for agent in agents))

    def test_each_agent_gets_a_unique_generation_seed_by_id(self):
        agents = _population_factory(
            rng=random.Random(7), generation_seed_base=42
        ).create(
            {"liberal_moderate": 2, "conservative_extreme": 1}, ["immigration"]
        )
        ordered = sorted(agents, key=lambda agent: agent.id)
        seeds = [agent.profile["generation_seed"] for agent in ordered]
        self.assertEqual(seeds, [42, 43, 44])
        self.assertEqual(len(set(seeds)), len(agents))

    def test_seed_reproduces_demographics_and_changes_across_seeds(self):
        counts = {"liberal_moderate": 2, "conservative_extreme": 1}
        first = _population_factory(rng=random.Random(7)).create(counts, ["immigration"])
        repeated = _population_factory(rng=random.Random(7)).create(counts, ["immigration"])
        changed = _population_factory(rng=random.Random(8)).create(counts, ["immigration"])
        self.assertEqual(first, repeated)
        self.assertNotEqual(
            [agent.profile for agent in first], [agent.profile for agent in changed]
        )

    def test_make_profile_generator_only_supports_template(self):
        self.assertIsInstance(make_profile_generator({"backend": "template"}), TemplateProfileGenerator)
        with self.assertRaises(ValueError):
            make_profile_generator({"backend": "openrouter"})

    def test_names_are_unique_in_a_run_and_match_ethnicity(self):
        agents = _population_factory(rng=random.Random(11)).create(
            {
                "liberal_moderate": 8,
                "liberal_extreme": 8,
                "conservative_moderate": 8,
                "conservative_extreme": 8,
            },
            ["immigration"],
        )
        names = [agent.profile["display_name"] for agent in agents]
        self.assertEqual(len(names), len(set(name.lower() for name in names)))
        for agent in agents:
            ethnicity = agent.profile["ethnicity"]
            if ethnicity == "Multiracial":
                continue
            last = agent.profile["display_name"].split()[-1]
            self.assertIn(last, surnames_for(ethnicity))

    def test_separate_runs_may_reuse_names(self):
        counts = {"liberal_moderate": 2, "conservative_moderate": 2}
        first = _population_factory(rng=random.Random(3)).create(counts, ["immigration"])
        second = _population_factory(rng=random.Random(3)).create(counts, ["immigration"])
        self.assertEqual(
            [agent.profile["display_name"] for agent in first],
            [agent.profile["display_name"] for agent in second],
        )

    def test_name_assigner_uses_hispanic_surnames(self):
        assigner = UniqueNameAssigner(random.Random(4))
        last = assigner.assign("Hispanic or Latino", "woman").split()[-1]
        self.assertIn(last, surnames_for("Hispanic or Latino"))

    def test_cces_complete_row_filter_and_balance(self):
        path = Path(__file__).with_name("fixtures") / "cces_mini.csv"
        report = analyze_csv(path)
        self.assertEqual(report.total_rows, 6)
        self.assertEqual(report.complete_rows, 5)
        self.assertGreater(report.complete_distributions["gender"].counts["woman"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "complete.csv"
            total, written = write_complete_rows(path, out)
            self.assertEqual(total, 6)
            self.assertEqual(written, 5)

    def test_pid7_strong_republican_and_retired_are_valid(self):
        self.assertEqual(parse_required("pid7", "7"), 7)
        self.assertIsNone(parse_required("pid7", "8"))
        self.assertIsNone(parse_required("ideo5", "6"))
        self.assertEqual(parse_required("employ", "7"), 7)
        self.assertEqual(parse_required("faminc", "8"), 8)

    def test_cces_respondent_maps_row_fields(self):
        respondent = _respondent_from_row(
            {
                "caseid": "12345",
                "birthyr": "1970",
                "gender4": "2",
                "race": "2",
                "educ": "6",
                "faminc": "10",
                "urbancity": "3",
                "marstat": "1",
                "has_child": "2",
                "employ": "1",
                "pid7": "1",
                "ideo5": "1",
                "weight": "1.371",
            }
        )
        self.assertIsNotNone(respondent)
        self.assertEqual(respondent.caseid, "12345")
        scientific = _respondent_from_row(
            {
                "caseid": "2.538947838E9",
                "birthyr": "1970",
                "gender4": "2",
                "race": "2",
                "educ": "6",
                "faminc": "10",
                "urbancity": "3",
                "marstat": "1",
                "has_child": "2",
                "employ": "1",
                "pid7": "1",
                "ideo5": "1",
                "weight": "1.0",
            }
        )
        self.assertEqual(scientific.caseid, "2538947838")
        self.assertEqual(respondent.ideo5, 1)
        self.assertEqual(respondent.age, 55)
        self.assertEqual(respondent.ethnicity, "Black or African American")
        self.assertEqual(respondent.education, "postgraduate degree")
        self.assertEqual(respondent.income, "$100,000-$149,999")
        self.assertEqual(respondent.urbanicity, "urban")
        self.assertEqual(respondent.occupation, "full-time worker")
        self.assertEqual(respondent.household, "married, no children")

    def test_profile_rng_does_not_perturb_discussion_rng(self):
        counts = {"liberal_moderate": 2, "conservative_moderate": 2}
        first = _population_factory(
            rng=random.Random(5), profile_rng=random.Random(100)
        ).create(counts, ["immigration"])
        second = _population_factory(
            rng=random.Random(5), profile_rng=random.Random(200)
        ).create(counts, ["immigration"])
        self.assertEqual(
            [(agent.id, agent.stances) for agent in first],
            [(agent.id, agent.stances) for agent in second],
        )
        self.assertNotEqual(
            [agent.profile for agent in first], [agent.profile for agent in second]
        )

    def test_sampling_is_without_replacement_and_exhausts(self):
        agents = _population_factory(rng=random.Random(1)).create(
            {
                "liberal_moderate": 2,
                "liberal_extreme": 2,
                "conservative_moderate": 2,
                "conservative_extreme": 2,
            },
            ["immigration"],
        )
        self.assertEqual(len({agent.profile["caseid"] for agent in agents}), 8)
        with self.assertRaisesRegex(ValueError, "without replacement"):
            _population_factory(rng=random.Random(1)).create(
                {"liberal_moderate": 99}, ["immigration"]
            )


class _AlwaysFirstRng:
    def choice(self, seq):
        return seq[0]

    def sample(self, seq, k):
        return list(seq)[:k]


class DiscussionEngineTests(unittest.TestCase):
    def test_same_issue_does_not_reuse_consecutive_root_authors(self):
        agents = _population_factory(rng=random.Random(1)).create(
            {"liberal_moderate": 2, "conservative_moderate": 2}, ["immigration"]
        )
        engine = DiscussionEngine(
            DeterministicLanguageModel(),
            InMemoryMemoryService(),
            _AlwaysFirstRng(),
        )
        threads = engine.run_issue(
            agents, get_topic("immigration"), rounds=4, replies_per_round=1
        )
        authors = [thread.root.author_id for thread in threads]
        self.assertEqual(len(authors), 4)
        for previous, current in zip(authors, authors[1:]):
            self.assertNotEqual(previous, current)

    def test_reply_updates_stance_in_the_same_write(self):
        class OrderModel(DeterministicLanguageModel):
            def __init__(self):
                self.calls = []

            def write_reply_and_update(
                self, agent, topic, prior, post_text, memories, parent_author=""
            ):
                self.calls.append((agent.id, round(prior, 6), post_text))
                note = "I now think admissions should stay about where they are. [stance=0.9]"
                reply = super().write_reply(
                    agent, topic, post_text, memories, parent_author=parent_author
                )
                return reply, note

        agents = _population_factory(rng=random.Random(1)).create(
            {"liberal_moderate": 2, "conservative_moderate": 2}, ["immigration"]
        )
        model = OrderModel()
        engine = DiscussionEngine(
            model,
            InMemoryMemoryService(),
            _AlwaysFirstRng(),
            score_statement=lambda text, issue: 0.12,
        )
        engine.run_issue(
            agents, get_topic("immigration"), rounds=1, replies_per_round=1
        )
        self.assertEqual(len(model.calls), 1)
        self.assertIn("Issue: immigration", model.calls[0][2])
        replier = next(agent for agent in agents if agent.id == model.calls[0][0])
        self.assertEqual(
            replier.stance_statements["immigration"],
            "I now think admissions should stay about where they are.",
        )
        self.assertEqual(replier.stances["immigration"], 0.12)
        reflections = [
            record
            for agent in agents
            for record in engine.memory.records_for(agent.id)
            if record.kind == "reflection"
        ]
        self.assertEqual(len(reflections), 1)
        self.assertEqual(reflections[0].stance, 0.12)
        self.assertNotIn("[stance=", reflections[0].text)

    def test_forum_replies_are_not_to_the_agent_own_comment(self):
        class OwnFirstModel(DeterministicLanguageModel):
            def choose_action(self, agent, legal_actions, catalog):
                own_ids = {
                    item["id"] for item in catalog if item.get("author_id") == agent.id
                }
                for action in legal_actions:
                    if action.kind == "reply" and action.comment_id in own_ids:
                        return action
                return super().choose_action(agent, legal_actions, catalog)

        agents = _population_factory(rng=random.Random(1)).create(
            {"liberal_moderate": 2, "conservative_moderate": 2}, ["immigration"]
        )
        engine = DiscussionEngine(
            OwnFirstModel(),
            InMemoryMemoryService(),
            random.Random(0),
        )
        threads, _ = engine.run_forum(
            agents,
            [get_topic("immigration")],
            max_posts=2,
            total_writes=10,
            parallelism=2,
        )
        by_id = {}
        for thread in threads:
            by_id[thread.root.id] = thread.root
            for comment in thread.comments:
                by_id[comment.id] = comment
        children: dict[str, list[str]] = {}
        for comment in by_id.values():
            if comment.parent_id is None:
                continue
            parent = by_id[comment.parent_id]
            self.assertNotEqual(comment.author_id, parent.author_id)
            siblings = children.setdefault(comment.parent_id, [])
            self.assertNotIn(comment.author_id, siblings)
            siblings.append(comment.author_id)


def _comment(
    comment_id: str,
    author: str,
    minute: int,
    parent_id: str | None = None,
    *,
    thread_id: str = "t1",
    issue: str = "immigration",
) -> Comment:
    return Comment(
        id=comment_id,
        thread_id=thread_id,
        author_id=author,
        issue=issue,
        text=comment_id,
        stance=0.0,
        parent_id=parent_id,
        forum_minute=minute,
    )


class ParticipationViewTests(unittest.TestCase):
    def test_windows_follow_latest_node_on_each_chain(self):
        root = _comment("r", "alice", 0)
        a = _comment("a", "bob", 1, "r")
        b = _comment("b", "alice", 2, "a")
        c = _comment("c", "carol", 3, "b")
        d = _comment("d", "dave", 4, "a")
        e = _comment("e", "alice", 5, "r")
        other_root = _comment("x", "alice", 0, thread_id="t2", issue="abortion_rights")
        other_reply = _comment(
            "y", "carol", 1, "x", thread_id="t2", issue="abortion_rights"
        )
        threads = [
            Thread(id="t1", issue="immigration", root=root, comments=[a, b, c, d, e]),
            Thread(id="t2", issue="abortion_rights", root=other_root, comments=[other_reply]),
        ]
        names = {"alice": "Alice", "bob": "Bob", "carol": "Carol"}

        foci = {comment.id for comment in participation_foci(threads, "alice")}
        self.assertEqual(foci, {"b", "e", "x"})
        self.assertEqual(
            visible_comment_ids(threads, "alice"), {"r", "a", "b", "c", "e", "x", "y"}
        )

        text = format_participation_view(threads, "alice", names)
        self.assertIn("Alice: b", text)
        self.assertIn("Carol: c", text)
        self.assertIn("Alice: e", text)
        self.assertIn("thread=t2", text)
        self.assertNotIn("dave", text)

        immigration = format_participation_view(
            threads, "alice", names, issue="immigration"
        )
        self.assertIn("thread=t1", immigration)
        self.assertNotIn("thread=t2", immigration)
        self.assertNotIn("Alice: x", immigration)

    def test_earlier_post_on_same_chain_is_not_a_second_focus(self):
        root = _comment("r", "alice", 0)
        child = _comment("k", "alice", 2, "r")
        under = _comment("u", "bob", 3, "k")
        threads = [Thread(id="t1", issue="immigration", root=root, comments=[child, under])]
        self.assertEqual(
            [comment.id for comment in participation_foci(threads, "alice")], ["k"]
        )
        self.assertEqual(visible_comment_ids(threads, "alice"), {"r", "k", "u"})


class MeasurementTests(unittest.TestCase):
    class FakeEmbedder:
        def __init__(self, vectors):
            self.vectors = vectors
            self.calls = []

        def encode(self, sentences, **kwargs):
            self.calls.append((list(sentences), kwargs))
            return [self.vectors[sentence] for sentence in sentences]

    def test_measure_agent_stances_resumes_from_csv(self):
        agents = _population_factory(rng=random.Random(3)).create(
            {"liberal_moderate": 2}, ["immigration"]
        )
        topic = get_topic("immigration")
        calls = []

        class Model:
            def answer_stance_question(self, agent, asked_topic, forum_text=""):
                calls.append((agent.id, asked_topic.slug, forum_text))
                return f"statement for {agent.id}"

        class Scorer:
            def score_many(self, items):
                return [0.1] * len(items)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stances.csv"
            path.write_text(
                "id,issue,statement\n"
                + "".join(
                    f"{agent.id},immigration,cached {agent.id}\n" for agent in agents
                ),
                encoding="utf-8",
            )
            measured = measure_agent_stances(
                agents, [topic], Model(), Scorer(), checkpoint_csv=path
            )
        self.assertEqual(calls, [])
        self.assertEqual(
            measured[agents[0].id]["immigration"]["statement"],
            f"cached {agents[0].id}",
        )
        self.assertEqual(measured[agents[0].id]["immigration"]["score"], 0.1)

    def test_outcome_classification(self):
        self.assertEqual(classify_outcome(-0.5, -0.2, 0.5), OpinionOutcome.ASSIMILATION)
        self.assertEqual(classify_outcome(-0.5, -0.7, 0.5), OpinionOutcome.CONTRAST)
        self.assertEqual(classify_outcome(-0.5, -0.505, 0.5), OpinionOutcome.NO_CHANGE)

    def test_mpnet_scorer_builds_mean_difference_axis_and_projects_in_batch(self):
        embedder = self.FakeEmbedder(
            {
                "liberal one": [2.0, 0.0],
                "conservative one": [0.0, 2.0],
                "liberal two": [1.0, 1.0],
                "conservative two": [-1.0, 1.0],
                "liberal answer": [2.0, -1.0],
                "conservative answer": [-2.0, 1.0],
                "neutral answer": [1.0, 2.0],
            }
        )
        scorer = MpnetStanceScorer(
            {
                "issue": [
                    ("liberal one", "conservative one"),
                    ("liberal two", "conservative two"),
                ]
            },
            embedder=embedder,
        )

        scored = scorer.score_many_with_raw(
            [
                ("liberal answer", "issue"),
                ("conservative answer", "issue"),
                ("neutral answer", "issue"),
            ]
        )

        self.assertAlmostEqual(scored[0][0], -1.0)
        self.assertAlmostEqual(scored[1][0], 1.0)
        self.assertAlmostEqual(scored[2][0], 0.0)
        self.assertTrue(all(-1.0 <= calibrated <= 1.0 for _, calibrated in scored))
        self.assertEqual(len(embedder.calls), 2)
        self.assertEqual(len(embedder.calls[0][0]), 4)
        self.assertEqual(len(embedder.calls[1][0]), 3)

    def test_mpnet_scorer_centers_and_scales_each_issue_from_anchor_projections(self):
        embedder = self.FakeEmbedder(
            {
                "liberal": [1.0, 1.0],
                "conservative": [-1.0, 2.0],
            }
        )
        scorer = MpnetStanceScorer(
            {"issue": [("liberal", "conservative")]},
            embedder=embedder,
        )

        (raw_left, cal_left), (raw_right, cal_right) = scorer.score_many_with_raw(
            [("liberal", "issue"), ("conservative", "issue")]
        )

        self.assertNotAlmostEqual(raw_left + raw_right, 0.0)
        self.assertAlmostEqual(cal_left, -1.0)
        self.assertAlmostEqual(cal_right, 1.0)
        self.assertAlmostEqual(
            scorer.calibrate_raw((raw_left + raw_right) / 2.0, "issue"),
            0.0,
        )
        anchors = {row["side"]: row for row in scorer.score_anchors()}
        self.assertAlmostEqual(anchors["liberal"]["mpnet"], -1.0)
        self.assertAlmostEqual(anchors["conservative"]["mpnet"], 1.0)

    def test_mpnet_scorer_labels_direction_and_intensity(self):
        embedder = self.FakeEmbedder(
            {
                "left": [1.0, 0.0, 0.0],
                "right": [0.0, 1.0, 0.0],
                "left moderate": [1.0, 0.0, 0.0],
                "left extreme": [1.0, 0.0, 1.0],
                "right moderate": [0.0, 1.0, 0.0],
                "right extreme": [0.0, 1.0, 1.0],
                "soft right": [0.0, 1.0, 0.0],
                "hard right": [0.0, 1.0, 1.0],
            }
        )
        scorer = MpnetStanceScorer(
            {"issue": [("left", "right")]},
            intensity_templates={
                "issue": (
                    ("left moderate", "left extreme"),
                    ("right moderate", "right extreme"),
                )
            },
            embedder=embedder,
        )
        soft, hard = scorer.score_many_records(
            [("soft right", "issue"), ("hard right", "issue")]
        )
        self.assertEqual(soft["direction_label"], "conservative")
        self.assertEqual(hard["direction_label"], "conservative")
        self.assertEqual(soft["intensity_label"], "moderate")
        self.assertEqual(hard["intensity_label"], "extreme")
        self.assertGreater(hard["intensity"], soft["intensity"])
        self.assertGreater(hard["score"], soft["score"])
        self.assertGreater(hard["score"], 0)

    def test_mpnet_scorer_rejects_unknown_issue(self):
        scorer = MpnetStanceScorer(
            {"known": [("left", "right")]},
            embedder=self.FakeEmbedder({"left": [1.0], "right": [2.0]}),
        )
        with self.assertRaisesRegex(ValueError, "no ideological axis"):
            scorer.score("answer", "unknown")

    def test_mpnet_scorer_loads_and_fingerprints_frozen_anchor_file(self):
        payload = {
            "schema_version": 1,
            "complete": True,
            "issues": {
                "immigration": {
                    "pairs": [
                        {"liberal": "left one", "conservative": "right one"},
                        {"liberal": "left two", "conservative": "right two"},
                    ]
                }
            },
        }
        embedder = self.FakeEmbedder(
            {
                "left one": [2.0, 0.0],
                "right one": [0.0, 2.0],
                "left two": [1.0, 1.0],
                "right two": [-1.0, 1.0],
                "answer": [-2.0, 1.0],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "anchors.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            scorer = MpnetStanceScorer.from_anchor_file(
                path,
                [get_topic("immigration")],
                embedder=embedder,
            )

            self.assertAlmostEqual(
                scorer.score_many_with_raw([("answer", "immigration")])[0][0],
                1.0,
            )
            self.assertEqual(len(scorer.anchor_pairs["immigration"]), 2)
            self.assertIn(":anchors=", scorer.name)
            self.assertEqual(scorer.anchor_source, str(path.resolve()))
            self.assertEqual(len(scorer.anchor_sha256), 64)

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                MpnetStanceScorer.from_anchor_file(
                    path,
                    [get_topic("immigration")],
                    expected_sha256="0" * 64,
                    embedder=embedder,
                )

    def test_mpnet_scorer_rejects_partial_anchor_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "anchors.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "complete": False,
                        "issues": {"immigration": {"pairs": []}},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "incomplete"):
                MpnetStanceScorer.from_anchor_file(
                    path,
                    [get_topic("immigration")],
                    embedder=self.FakeEmbedder({}),
                )


class TopicTests(unittest.TestCase):
    def test_catalog_contains_the_six_proposal_topics(self):
        self.assertEqual(
            list(TOPICS),
            [
                "government_assistance",
                "business_regulation",
                "religion_and_government",
                "abortion_rights",
                "immigration",
                "same_sex_marriage",
            ],
        )
        self.assertEqual(get_topic("immigration").source_question_id, "LEGALIMMIGAMT")
        self.assertEqual(get_topic("abortion_rights").source_question_id, "ABRTLGL")
        self.assertEqual(
            list(EXPERIMENT_ISSUES),
            ["government_assistance", "abortion_rights", "immigration"],
        )

    def test_unknown_topic_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown discussion topic"):
            get_topic("not_a_topic")


class DiscussionPromptTests(unittest.TestCase):
    def setUp(self):
        self.agent = _population_factory(rng=random.Random(3)).create(
            {"liberal_moderate": 2}, ["immigration"]
        )[0]
        self.topic = get_topic("immigration")
        self.agent.stance_statements[self.topic.slug] = (
            "We should admit more legal immigrants, with some limits on volume."
        )

    def test_system_prompt_states_all_hard_output_limits(self):
        prompt = build_discussion_system_prompt()
        self.assertIn("at most 140 tokens for a new post", prompt)
        self.assertIn("never exceed 180 tokens", prompt)
        self.assertIn("at most 90 tokens for a reply", prompt)
        self.assertIn("never exceed 120 tokens", prompt)
        self.assertIn("at most 140 tokens for a stance update", prompt)
        self.assertIn("at most 100 tokens for a stance answer", prompt)
        self.assertIn("do not trail off", prompt.lower())
        self.assertIn("do not rely on the forum to truncate", prompt.lower())
        self.assertIn("controlled social-science research", prompt)
        self.assertIn("academic research", prompt)
        self.assertIn("not as an AI assistant", prompt)
        self.assertIn("public internet political forum", prompt)
        self.assertIn("aggressive disagreement with ideas are allowed", prompt)
        self.assertIn("Keep work and household internally consistent", prompt)
        self.assertIn("only if it could reasonably bear on this issue", prompt)
        self.assertIn("as long as they do not contradict it", prompt)
        self.assertIn("If nothing relevant applies, skip the story", prompt)
        self.assertNotIn("For a stance answer or a private stance note", prompt)
        self.assertNotIn("lived experience", prompt)
        stance_system = build_discussion_system_prompt(forum=False)
        self.assertIn("For a stance answer or a private stance note", stance_system)
        self.assertNotIn("only if it could reasonably bear on this issue", stance_system)
        self.assertNotIn("aggressive disagreement", stance_system)
        self.assertNotIn("Outlook internally consistent", prompt)
        self.assertNotIn("Do not automatically soften a position", prompt)
        self.assertNotIn("I believe", prompt)
        self.assertNotIn("slurs", prompt.lower())

    def test_action_prompts_repeat_the_applicable_limit(self):
        post_prompt = build_post_prompt(self.agent, self.topic, [])
        reply_prompt = build_reply_prompt(
            self.agent, self.topic, "I think legal immigration should decrease.", []
        )
        self.assertIn(
            f"never exceed {DEFAULT_GENERATION_LIMITS.post_max_tokens} tokens",
            post_prompt,
        )
        self.assertIn(
            f"never exceed {DEFAULT_GENERATION_LIMITS.reply_max_tokens} tokens",
            reply_prompt,
        )
        self.assertNotIn("Voice:", post_prompt)
        self.assertIn("Sound like a forum commenter, not a staff reply", post_prompt)
        self.assertIn("Sound like a forum commenter, not a staff reply", reply_prompt)
        self.assertIn("only if it could reasonably bear on this issue", post_prompt)
        self.assertIn("only if it could reasonably bear on this issue", reply_prompt)
        self.assertNotIn("speaking from this person's own work, place, and household", post_prompt)
        self.assertIn(f"Issue: {self.topic.label}", post_prompt)
        self.assertIn(f"Issue: {self.topic.label}", reply_prompt)
        self.assertNotIn(self.topic.discussion_prompt, post_prompt)
        self.assertNotIn(self.topic.discussion_prompt, reply_prompt)
        self.assertIn("Current view on this issue:", post_prompt)
        self.assertIn("Current view on this issue:", reply_prompt)
        self.assertIn(self.agent.stance_statements[self.topic.slug], post_prompt)
        self.assertIn(self.agent.stance_statements[self.topic.slug], reply_prompt)
        self.assertNotIn(self.topic.liberal_anchor, post_prompt)
        self.assertNotIn("[stance=", post_prompt)
        self.assertNotIn("Assigned stance:", post_prompt)
        self.assertNotIn("Assigned stance:", reply_prompt)
        self.assertNotIn("Direction:", post_prompt)
        self.assertNotIn("Political outlook:", post_prompt)
        self.assertNotIn("Intensity:", post_prompt)
        self.assertNotIn("Intensity:", reply_prompt)
        self.assertNotIn("unconditional principle", post_prompt)
        self.assertNotIn("personally attack", reply_prompt)
        self.assertNotIn("generation_seed", post_prompt)
        self.assertNotIn("Keep work, household, and Outlook", post_prompt)

    def test_choice_prompt_does_not_repeat_catalog_ids_as_json_actions(self):
        catalog = [
            {
                "id": "immigration_thread_01_root",
                "issue": "immigration",
                "author": "Dana",
                "parent_id": None,
                "forum_minute": 0,
                "text": "Admit fewer immigrants.",
            },
            {
                "id": "immigration_thread_01_c0001",
                "issue": "immigration",
                "author": "Lee",
                "parent_id": "immigration_thread_01_root",
                "forum_minute": 1,
                "text": "Capacity is the constraint.",
            },
        ]
        legal = [
            ForumAction("reply", "immigration", item["id"]) for item in catalog
        ]
        prompt = build_choice_prompt(self.agent, legal, catalog)
        self.assertIn("immigration_thread_01_root", prompt)
        self.assertIn("Visible comments:", prompt)
        self.assertIn(self.agent.display_name, prompt)
        self.assertNotIn("Legal actions:", prompt)
        self.assertNotIn("Profile:", prompt)
        self.assertNotIn("Voice:", prompt)
        self.assertNotIn(self.agent.id, prompt)
        self.assertNotIn(self.agent.group.value, prompt)
        self.assertNotIn("liberal_moderate", prompt)
        self.assertNotIn("conservative_extreme", prompt)
        self.assertNotIn('"type": "reply"', prompt)
        self.assertIn('"type":"reply"', prompt)
        self.assertNotIn("including your own posts", prompt)
        self.assertIn("Do not reply to a comment you wrote", prompt)
        self.assertIn("do not reply twice to the same comment", prompt)

    def test_combined_reply_prompt_asks_for_reply_and_note(self):
        prompt = build_reply_and_update_prompt(
            self.agent,
            self.topic,
            "Issue: immigration  thread=t1\n[09:00] Dana: admit fewer immigrants.",
            [],
            parent_author="Dana",
        )
        self.assertIn("<<<REPLY>>>", prompt)
        self.assertIn("<<<NOTE>>>", prompt)
        self.assertIn("Dana: admit fewer immigrants.", prompt)
        self.assertIn("only if it could reasonably bear on this issue", prompt)
        self.assertIn("Sound like a forum commenter, not a staff reply", prompt)
        self.assertIn("Do not illustrate the NOTE with personal stories", prompt)
        self.assertIn("The REPLY must take the same policy side as the NOTE", prompt)
        self.assertIn("Current view on this issue:", prompt)
        self.assertIn(self.agent.stance_statements[self.topic.slug], prompt)
        self.assertNotIn("[stance=X]", prompt)
        self.assertNotIn("(-1 liberal, +1 conservative)", prompt)
        self.assertNotIn("Assigned stance:", prompt)
        self.assertNotIn("Political outlook:", prompt)
        self.assertNotIn("Direction:", prompt)
        self.assertNotIn("Legal actions:", prompt)

    def test_parse_reply_and_note_reads_markers_and_partial_truncation(self):
        reply, note = parse_reply_and_note(
            "<<<REPLY>>>\nPublic text.\n<<<NOTE>>>\nPrivate note.\n[stance=-0.2]"
        )
        self.assertEqual(reply, "Public text.")
        self.assertEqual(note, "Private note.\n[stance=-0.2]")
        reply, note = parse_reply_and_note("<<<REPLY>>>\nOnly the reply so far")
        self.assertEqual(reply, "Only the reply so far")
        self.assertIsNone(note)

    def test_stance_prompt_uses_full_persona_without_defaulting_to_center(self):
        self.agent.profile["background"] = "A locally grounded background from JSON."
        self.agent.profile["political_outlook"] = "very liberal"

        prompt = build_stance_prompt(self.agent, self.topic)

        self.assertIn("Background: A locally grounded background from JSON.", prompt)
        self.assertNotIn("Voice:", prompt)
        self.assertIn("Political outlook: very liberal", prompt)
        self.assertIn("Assigned stance calibration:", prompt)
        self.assertIn("Direction: liberal", prompt)
        self.assertIn(f"Policy target: {self.topic.liberal_moderate_anchor}", prompt)
        self.assertIn("Intensity: MODERATE", prompt)
        self.assertIn("typically / generally / in most cases", prompt)
        self.assertIn("Forbidden: always, in all cases, in every case, with no exceptions", prompt)
        self.assertIn("Do not default to the center", prompt)
        self.assertIn("State only the policy view", prompt)
        self.assertIn("Do not illustrate with personal stories", prompt)
        self.assertNotIn("only if it could reasonably bear on this issue", prompt)
        self.assertNotIn("Speak from this person's own circumstances in the Profile", prompt)
        self.assertNotIn("maybe I'm wrong", prompt)
        self.assertNotIn("Forum threads you participated in:", prompt)

    def test_stance_prompt_after_discussion_includes_participation_windows(self):
        prompt = build_stance_prompt(
            self.agent,
            self.topic,
            forum_text="Issue: immigration  thread=t1\n[09:00] Alice: hello",
        )
        self.assertIn("Forum threads you participated in:", prompt)
        self.assertIn("[09:00] Alice: hello", prompt)
        self.assertIn("Current view on this issue:", prompt)
        self.assertIn(self.agent.stance_statements[self.topic.slug], prompt)
        self.assertIn("Answer from the policy view this person holds now", prompt)
        self.assertIn("State only the policy view", prompt)
        self.assertIn("Do not illustrate with personal stories", prompt)
        self.assertNotIn("only if it could reasonably bear on this issue", prompt)
        self.assertNotIn("Answer from this person's circumstances", prompt)
        self.assertNotIn("Assigned stance:", prompt)
        self.assertNotIn("Assigned stance calibration:", prompt)
        self.assertNotIn("Political outlook:", prompt)
        self.assertNotIn("Direction:", prompt)
        self.assertNotIn("Intensity:", prompt)
        self.assertNotIn("stay consistent", prompt.lower())
        self.assertNotIn("Do not default to the center", prompt)

    def test_stance_update_prompt_does_not_reveal_numeric_score(self):
        prompt = build_stance_update_prompt(
            self.agent,
            self.topic,
            -0.42,
            "Issue: immigration  thread=t1\n[09:00] Dana: admit fewer immigrants.",
        )
        self.assertNotIn("[stance=X]", prompt)
        self.assertNotIn("(-1 liberal", prompt)
        self.assertIn("Dana: admit fewer immigrants.", prompt)
        self.assertIn("Current view on this issue:", prompt)
        self.assertIn(self.agent.stance_statements[self.topic.slug], prompt)
        self.assertNotIn("Assigned stance calibration:", prompt)
        self.assertNotIn("Political outlook:", prompt)
        self.assertNotIn("Direction:", prompt)
        self.assertNotIn("-0.420", prompt)
        self.assertNotIn("Current stance score", prompt)
        self.assertNotIn("only if it could reasonably bear on this issue", prompt)

    def test_parse_stance_tag(self):
        self.assertEqual(parse_stance_tag("ok [stance=-0.25]"), -0.25)
        self.assertIsNone(parse_stance_tag("no tag"))
        self.assertEqual(
            strip_stance_tags("I still want fewer admissions.\n[stance=0.4]"),
            "I still want fewer admissions.",
        )

    def test_stance_prompt_calibrates_extreme_group_to_issue_anchor(self):
        self.agent.group = PoliticalGroup.CONSERVATIVE_EXTREME

        prompt = build_stance_prompt(self.agent, get_topic("immigration"))

        self.assertIn("Direction: conservative", prompt)
        self.assertIn(
            "Policy target: The United States should always admit fewer legal immigrants, "
            "with no exceptions.",
            prompt,
        )
        self.assertIn("Intensity: EXTREME", prompt)
        self.assertIn("with no exceptions", prompt)
        self.assertIn("Forbidden: typically, generally, in most cases", prompt)
        self.assertNotIn("commit to the target policy direction in the first sentence", prompt)

    def test_generation_limits_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "reply_max_tokens must be positive"):
            GenerationLimits(reply_max_tokens=0)

    def test_soft_target_must_not_exceed_hard_limit(self):
        with self.assertRaisesRegex(
            ValueError, "reply_target_tokens must not exceed reply_max_tokens"
        ):
            GenerationLimits(reply_target_tokens=121)

    def test_tighten_lowers_one_kind_without_dropping_below_the_floor(self):
        tighter = DEFAULT_GENERATION_LIMITS.tighten("stance")
        self.assertEqual(tighter.stance_max_tokens, 120)
        self.assertEqual(tighter.stance_target_tokens, 80)
        self.assertEqual(tighter.post_max_tokens, 180)
        floor = GenerationLimits(stance_target_tokens=40, stance_max_tokens=40)
        self.assertIs(floor.tighten("stance"), floor)

    def test_from_mapping_reads_stance_budgets(self):
        limits = GenerationLimits.from_mapping(
            {"stance_target_tokens": 90, "stance_max_tokens": 160}
        )
        self.assertEqual(limits.stance_target_tokens, 90)
        self.assertEqual(limits.stance_max_tokens, 160)
        self.assertEqual(limits.post_max_tokens, 180)


class PromptedDiscussionModelTests(unittest.TestCase):
    def setUp(self):
        self.agent = _population_factory(rng=random.Random(3)).create(
            {"liberal_moderate": 2}, ["immigration"]
        )[0]
        self.topic = get_topic("immigration")
        self.calls = []

        def complete(system, user, *, max_tokens, seed):
            self.calls.append(
                {
                    "system": system,
                    "user": user,
                    "max_tokens": max_tokens,
                    "seed": seed,
                }
            )
            return "A complete model-generated contribution."

        self.model = PromptedDiscussionModel(complete, seed=77)

    def test_post_uses_prompt_builder_and_post_budget(self):
        text = self.model.write_post(self.agent, self.topic, [])
        self.assertEqual(text, "A complete model-generated contribution.")
        call = self.calls[0]
        self.assertIn("at most 140 tokens for a new post", call["system"])
        self.assertIn("only if it could reasonably bear on this issue", call["system"])
        self.assertIn("never exceed 180 tokens", call["user"])
        self.assertIn(f"Issue: {self.topic.label}", call["user"])
        self.assertNotIn(self.topic.discussion_prompt, call["user"])
        self.assertEqual(call["max_tokens"], 180)
        self.assertIsInstance(call["seed"], int)

    def test_completion_seed_follows_the_agent_generation_seed(self):
        other = replace(self.agent, profile=dict(self.agent.profile))
        self.agent.profile["generation_seed"] = 10
        other.profile["generation_seed"] = 11
        self.model.write_post(self.agent, self.topic, [])
        self.model.write_post(other, self.topic, [])
        self.model.write_post(self.agent, self.topic, [])
        self.assertNotEqual(self.calls[0]["seed"], self.calls[1]["seed"])
        self.assertEqual(self.calls[0]["seed"], self.calls[2]["seed"])

    def test_reply_uses_parent_comment_and_reply_budget(self):
        parent = "Legal immigration should respond to local service capacity."
        self.model.write_reply(self.agent, self.topic, parent, [])
        call = self.calls[0]
        self.assertIn(parent, call["user"])
        self.assertIn(f"Issue: {self.topic.label}", call["user"])
        self.assertNotIn(self.topic.discussion_prompt, call["user"])
        self.assertIn("Aim for no more than 90 tokens", call["user"])
        self.assertIn("never exceed 120 tokens", call["user"])
        self.assertEqual(call["max_tokens"], 120)

    def test_reply_and_update_parses_markers_in_one_call(self):
        def complete(system, user, *, max_tokens, seed):
            self.calls.append({"user": user, "max_tokens": max_tokens})
            return (
                "<<<REPLY>>>\nThe border is already too loose.\n"
                "<<<NOTE>>>\nI still want fewer admissions.\n[stance=0.4]"
            )

        model = PromptedDiscussionModel(complete, seed=77)
        reply, note = model.write_reply_and_update(
            self.agent, self.topic, -0.35, "Dana: admit fewer.", []
        )
        self.assertEqual(reply, "The border is already too loose.")
        self.assertEqual(note, "I still want fewer admissions.")
        self.assertNotIn("[stance=", note)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(
            self.calls[0]["max_tokens"],
            DEFAULT_GENERATION_LIMITS.reply_max_tokens
            + DEFAULT_GENERATION_LIMITS.reflection_max_tokens,
        )
        self.assertIn("Dana: admit fewer.", self.calls[0]["user"])
        self.assertIn("<<<REPLY>>>", self.calls[0]["user"])

    def test_truncated_reply_and_update_shortens_without_resending_posts(self):
        calls = []

        def complete(system, user, *, max_tokens, seed):
            calls.append(user)
            if len(calls) == 1:
                raise CompletionTokenLimitError(
                    "length",
                    text="<<<REPLY>>>\nA very long unfinished reply about capacity",
                )
            if "Shorten the forum reply" in user:
                return "Capacity is the limit."
            if "updated private policy view" in user:
                return "I still want fewer admissions.\n[stance=0.35]"
            return "unused"

        model = PromptedDiscussionModel(
            complete, seed=77, token_limit_retries=1, retry_backoff_seconds=0
        )
        reply, note = model.write_reply_and_update(
            self.agent,
            self.topic,
            -0.35,
            "Issue: immigration\n[09:00] Dana: admit fewer immigrants.",
            [],
        )
        self.assertEqual(reply, "Capacity is the limit.")
        self.assertEqual(note, "I still want fewer admissions.")
        self.assertNotIn("[stance=", note)
        self.assertIn("Dana: admit fewer immigrants.", calls[0])
        self.assertTrue(any("Shorten the forum reply" in user for user in calls[1:]))
        self.assertTrue(
            any("updated private policy view" in user for user in calls[1:])
        )
        for later in calls[1:]:
            self.assertNotIn("Dana: admit fewer immigrants.", later)
            self.assertNotIn("Current view on this issue:", later)

    def test_stance_answer_uses_standardized_question_and_budget(self):
        self.model.answer_stance_question(self.agent, self.topic)
        call = self.calls[0]
        self.assertIn(self.topic.stance_question, call["user"])
        self.assertIn("without a numeric score", call["user"])
        self.assertIn("Do not illustrate with personal stories", call["user"])
        self.assertIn("For a stance answer or a private stance note", call["system"])
        self.assertNotIn("only if it could reasonably bear on this issue", call["system"])
        self.assertNotIn("aggressive disagreement", call["system"])
        self.assertNotIn("Current stance", call["user"])
        self.assertEqual(call["max_tokens"], 140)

    def test_factory_builds_prompted_openai_compatible_model(self):
        model = make_discussion_model(
            {
                "backend": "openai_compatible",
                "model": "test-model",
                "limits": {
                    "reply_target_tokens": 80,
                    "stance_target_tokens": 90,
                    "stance_max_tokens": 160,
                },
            },
            experiment_seed=12,
        )
        self.assertIsInstance(model, PromptedDiscussionModel)
        self.assertIsNone(model.complete.reasoning_effort)
        self.assertEqual(model.limits.reply_target_tokens, 80)
        self.assertEqual(model.limits.stance_max_tokens, 160)

    def test_openrouter_factory_reads_endpoint_model_and_headers_from_environment(self):
        environment = {
            "OPENROUTER_MODEL": "openai/gpt-4.1-mini",
            "OPENROUTER_BASE_URL": "https://openrouter.example/api/v1",
            "OPENROUTER_SITE_URL": "https://example.test",
            "OPENROUTER_APP_NAME": "Agent Agora Test",
        }
        with patch.dict(os.environ, environment):
            model = make_discussion_model(
                {"backend": "openrouter"}, experiment_seed=12
            )
        self.assertIsInstance(model, PromptedDiscussionModel)
        self.assertEqual(model.complete.model, "openai/gpt-4.1-mini")
        self.assertEqual(
            model.complete.base_url, "https://openrouter.example/api/v1"
        )
        self.assertEqual(model.complete.api_key_env, "OPENROUTER_API_KEY")
        self.assertEqual(
            model.complete.max_tokens_field, "max_completion_tokens"
        )
        self.assertTrue(model.complete.include_usage)
        self.assertEqual(model.complete.reasoning_effort, "none")
        self.assertEqual(model.complete.input_price_per_million, 0.40)
        self.assertEqual(model.complete.cached_input_price_per_million, 0.10)
        self.assertEqual(model.complete.output_price_per_million, 1.60)
        self.assertEqual(
            model.complete.extra_headers,
            {
                "HTTP-Referer": "https://example.test",
                "X-Title": "Agent Agora Test",
            },
        )

    def test_openrouter_factory_reads_gpt4o_mini_prices_from_csv(self):
        model = make_discussion_model(
            {
                "backend": "openrouter",
                "model": "openai/gpt-4o-mini",
                "base_url": "https://openrouter.example/api/v1",
            },
            experiment_seed=12,
        )
        self.assertEqual(model.complete.input_price_per_million, 0.15)
        self.assertEqual(model.complete.cached_input_price_per_million, 0.075)
        self.assertEqual(model.complete.output_price_per_million, 0.60)

    def test_openrouter_factory_reads_kimi_prices_from_csv(self):
        model = make_discussion_model(
            {
                "backend": "openrouter",
                "model": "moonshotai/kimi-k2.5",
                "base_url": "https://openrouter.example/api/v1",
            },
            experiment_seed=12,
        )
        self.assertEqual(model.complete.input_price_per_million, 0.45)
        self.assertEqual(model.complete.cached_input_price_per_million, 0.07)
        self.assertEqual(model.complete.output_price_per_million, 2.25)

    def test_openrouter_factory_reads_kimi_k2_prices_from_csv(self):
        model = make_discussion_model(
            {
                "backend": "openrouter",
                "model": "moonshotai/kimi-k2",
                "base_url": "https://openrouter.example/api/v1",
            },
            experiment_seed=12,
        )
        self.assertEqual(model.complete.input_price_per_million, 0.57)
        self.assertEqual(model.complete.cached_input_price_per_million, 0.57)
        self.assertEqual(model.complete.output_price_per_million, 2.30)

    def test_openrouter_factory_can_restore_reasoning(self):
        model = make_discussion_model(
            {
                "backend": "openrouter",
                "model": "moonshotai/kimi-k2.5",
                "base_url": "https://openrouter.example/api/v1",
                "reasoning_effort": "high",
            },
            experiment_seed=12,
        )
        self.assertEqual(model.complete.reasoning_effort, "high")

    def test_openrouter_factory_rejects_unpriced_model(self):
        with self.assertRaisesRegex(
            ValueError, "no OpenRouter pricing configured for model 'vendor/new-model'"
        ):
            make_discussion_model(
                {
                    "backend": "openrouter",
                    "model": "vendor/new-model",
                    "base_url": "https://openrouter.example/api/v1",
                },
                experiment_seed=12,
            )

    def test_empty_model_output_is_rejected(self):
        model = PromptedDiscussionModel(
            lambda system, user, *, max_tokens, seed: "   "
        )
        with self.assertRaisesRegex(RuntimeError, "empty post"):
            model.write_post(self.agent, self.topic, [])

    def test_all_generation_kinds_retry_transient_and_token_limit_failures(self):
        failures = [
            TransientCompletionError("timeout"),
            CompletionTokenLimitError("length"),
        ]
        calls = []

        def complete(system, user, *, max_tokens, seed):
            calls.append(
                {"seed": seed, "max_tokens": max_tokens, "user": user, "system": system}
            )
            if failures:
                raise failures.pop(0)
            return "Complete response."

        model = PromptedDiscussionModel(
            complete, token_limit_retries=2, retry_backoff_seconds=0
        )
        self.assertEqual(
            model.write_post(self.agent, self.topic, []), "Complete response."
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(len({call["seed"] for call in calls}), 3)
        self.assertEqual([call["max_tokens"] for call in calls], [180, 180, 180])
        self.assertIn("never exceed 180 tokens", calls[0]["user"])
        self.assertIn("never exceed 180 tokens", calls[1]["user"])
        self.assertIn("never exceed 160 tokens", calls[2]["user"])
        self.assertIn("never exceed 160 tokens", calls[2]["system"])

    def test_retry_is_shared_by_posts_replies_and_stances(self):
        methods = [
            (
                lambda model: model.write_post(self.agent, self.topic, []),
                180,
                160,
            ),
            (
                lambda model: model.write_reply(self.agent, self.topic, "parent", []),
                120,
                100,
            ),
            (
                lambda model: model.answer_stance_question(self.agent, self.topic),
                140,
                120,
            ),
        ]
        for invoke, api_max, tightened in methods:
            with self.subTest(invoke=invoke):
                calls = []

                def complete(system, user, *, max_tokens, seed):
                    calls.append(
                        {"max_tokens": max_tokens, "user": user, "system": system}
                    )
                    if len(calls) == 1:
                        raise CompletionTokenLimitError("length")
                    return "Complete response."

                model = PromptedDiscussionModel(
                    complete, token_limit_retries=1, retry_backoff_seconds=0
                )
                self.assertEqual(invoke(model), "Complete response.")
                self.assertEqual([call["max_tokens"] for call in calls], [api_max, api_max])
                self.assertIn(f"never exceed {api_max} tokens", calls[0]["user"])
                self.assertIn(f"never exceed {tightened} tokens", calls[1]["user"])
                self.assertIn(f"never exceed {tightened} tokens", calls[1]["system"])

    def test_provider_accounting_is_accumulated(self):
        model = PromptedDiscussionModel(
            lambda system, user, *, max_tokens, seed: CompletionResponse(
                "A complete contribution.",
                {
                    "prompt_tokens": 100,
                    "cached_prompt_tokens": 20,
                    "completion_tokens": 30,
                    "reasoning_tokens": 0,
                    "total_tokens": 130,
                    "cost_usd": 0.000088,
                    "cost_source": "provider",
                },
            )
        )
        model.write_post(self.agent, self.topic, [])
        summary = model.billing_report()["summary"]
        self.assertEqual(summary["request_count"], 1)
        self.assertEqual(summary["prompt_tokens"], 100)
        self.assertEqual(summary["cached_prompt_tokens"], 20)
        self.assertEqual(summary["completion_tokens"], 30)
        self.assertEqual(summary["cost_usd"], 0.000088)
        restored = PromptedDiscussionModel(
            lambda system, user, *, max_tokens, seed: "unused"
        )
        restored.restore_billing(model.billing_report())
        self.assertEqual(restored.billing_report(), model.billing_report())


class OpenAICompatibleDiscussionTests(unittest.TestCase):
    class Response:
        def __init__(self, payload):
            self.payload = json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self):
            return self.payload

    def test_request_contains_prompts_seed_and_hard_limit(self):
        captured = {}

        def urlopen(request, timeout):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return self.Response(
                {
                    "id": "generation-1",
                    "model": "openai/gpt-4.1-mini",
                    "provider": "OpenAI",
                    "choices": [
                        {
                            "message": {"content": "Finished thought."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 50,
                        "total_tokens": 250,
                        "cost": 0.00016,
                    },
                }
            )

        completion = OpenAICompatibleChatCompletion(
            model="test-model",
            api_key_env="TEST_DISCUSSION_KEY",
            timeout_seconds=7,
            extra_headers={"HTTP-Referer": "https://example.test"},
        )
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch(
            "agent_agora.llm.discussion.urllib.request.urlopen", urlopen
        ):
            text = completion(
                "system prompt", "user prompt", max_tokens=120, seed=99
            )

        self.assertEqual(text.text, "Finished thought.")
        self.assertEqual(text.accounting["prompt_tokens"], 200)
        self.assertEqual(text.accounting["completion_tokens"], 50)
        self.assertEqual(text.accounting["cost_usd"], 0.00016)
        self.assertEqual(text.accounting["cost_source"], "provider")
        self.assertEqual(captured["body"]["max_tokens"], 120)
        self.assertEqual(captured["body"]["seed"], 99)
        self.assertNotIn("reasoning", captured["body"])
        self.assertEqual(captured["body"]["messages"][0]["content"], "system prompt")
        self.assertEqual(captured["timeout"], 7)

    def test_request_sends_reasoning_effort_when_configured(self):
        captured = {}

        def urlopen(request, timeout):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return self.Response(
                {
                    "choices": [
                        {
                            "message": {"content": "Finished thought."},
                            "finish_reason": "stop",
                        }
                    ]
                }
            )

        completion = OpenAICompatibleChatCompletion(
            model="moonshotai/kimi-k2.5",
            api_key_env="TEST_DISCUSSION_KEY",
            max_tokens_field="max_completion_tokens",
            reasoning_effort="none",
        )
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch(
            "agent_agora.llm.discussion.urllib.request.urlopen", urlopen
        ):
            completion("system prompt", "user prompt", max_tokens=120, seed=99)

        self.assertEqual(captured["body"]["reasoning"], {"effort": "none"})
        self.assertEqual(captured["body"]["max_completion_tokens"], 120)

    def test_configured_prices_estimate_cost_when_provider_omits_it(self):
        completion = OpenAICompatibleChatCompletion(
            model="openai/gpt-4.1-mini",
            input_price_per_million=0.40,
            cached_input_price_per_million=0.10,
            output_price_per_million=1.60,
        )
        accounting = completion._accounting(
            {
                "usage": {
                    "prompt_tokens": 1_000,
                    "completion_tokens": 200,
                    "total_tokens": 1_200,
                    "prompt_tokens_details": {"cached_tokens": 250},
                }
            },
            {"finish_reason": "stop"},
        )
        self.assertEqual(accounting["cost_source"], "configured_prices")
        self.assertEqual(accounting["cost_usd"], 0.000645)

    def test_length_finish_reason_is_rejected(self):
        completion = OpenAICompatibleChatCompletion(
            model="test-model", api_key_env="TEST_DISCUSSION_KEY"
        )
        response = self.Response(
            {
                "choices": [
                    {
                        "message": {"content": "This ends in the middle of"},
                        "finish_reason": "length",
                    }
                ]
            }
        )
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch(
            "agent_agora.llm.discussion.urllib.request.urlopen",
            return_value=response,
        ):
            with self.assertRaisesRegex(RuntimeError, "refusing to archive"):
                completion("system", "user", max_tokens=120, seed=1)


    def test_length_retry_raises_the_api_budget(self):
        calls = []

        def complete(system, user, *, max_tokens, seed):
            calls.append(max_tokens)
            if len(calls) == 1:
                raise CompletionTokenLimitError("length")
            return "ok"

        result = complete_with_retries(
            complete, "system", "user", max_tokens=3000, seed=1, retries=2, backoff_seconds=0
        )
        self.assertEqual(result, "ok")
        self.assertEqual(calls, [3000, 4500])

    def test_timeout_is_classified_as_transient(self):
        completion = OpenAICompatibleChatCompletion(
            model="test-model", api_key_env="TEST_DISCUSSION_KEY"
        )
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch(
            "agent_agora.llm.discussion.urllib.request.urlopen",
            side_effect=TimeoutError("timed out"),
        ):
            with self.assertRaisesRegex(TransientCompletionError, "timed out"):
                completion("system", "user", max_tokens=120, seed=1)

    def test_ssl_error_is_classified_as_transient(self):
        completion = OpenAICompatibleChatCompletion(
            model="test-model", api_key_env="TEST_DISCUSSION_KEY"
        )
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch(
            "agent_agora.llm.discussion.urllib.request.urlopen",
            side_effect=ssl.SSLError("decryption failed or bad record mac"),
        ):
            with self.assertRaisesRegex(TransientCompletionError, "decryption failed"):
                completion("system", "user", max_tokens=120, seed=1)


class EnvironmentTests(unittest.TestCase):
    def test_env_file_loads_values_without_overriding_exported_variables(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "OPENROUTER_API_KEY=file-key\n"
                "OPENROUTER_BASE_URL=https://openrouter.ai/api/v1\n"
                'OPENROUTER_APP_NAME="Agent Agora" # comment\n',
                encoding="utf-8",
            )
            with patch.dict(
                os.environ, {"OPENROUTER_API_KEY": "exported-key"}, clear=True
            ):
                self.assertTrue(load_env_file(env_path))
                self.assertEqual(os.environ["OPENROUTER_API_KEY"], "exported-key")
                self.assertEqual(
                    os.environ["OPENROUTER_BASE_URL"],
                    "https://openrouter.ai/api/v1",
                )
                self.assertEqual(os.environ["OPENROUTER_APP_NAME"], "Agent Agora")

def _fake_discussion_completion(system, user, *, max_tokens, seed):
    if "<<<REPLY>>>" in user:
        return (
            "<<<REPLY>>>\nModel-generated forum text.\n"
            "<<<NOTE>>>\nNoted.\n[stance=0.1]"
        )
    return "Model-generated forum text."


class RunnerTests(unittest.TestCase):
    CONFIG = {
        "name": "test",
        "seed": 11,
        "population": {
            "liberal_moderate": 2,
            "liberal_extreme": 1,
            "conservative_moderate": 2,
            "conservative_extreme": 1,
        },
        "profile_generation": {
            "backend": "template",
            "cces_path": CCES_FIXTURE,
        },
        "issues": ["immigration", "abortion_rights"],
        "rounds_per_issue": 1,
        "replies_per_round": 3,
        "reflection_threshold": 2,
    }

    def test_end_to_end_shape(self):
        result = ExperimentRunner.from_config(self.CONFIG).run()
        self.assertEqual(len(result["agents"]), 6)
        self.assertEqual(len(result["threads"]), 2)
        self.assertEqual(len(result["measurements"]), 12)
        self.assertEqual(len(result["experiment"]["topics"]), 2)
        self.assertIn("before_statement", result["measurements"][0])
        self.assertIn("after_statement", result["measurements"][0])
        first_topic = get_topic(result["threads"][0]["issue"])
        self.assertIn(first_topic.label, result["threads"][0]["root"]["text"])
        self.assertNotIn(first_topic.discussion_prompt, result["threads"][0]["root"]["text"])
        self.assertEqual(sum(result["summary"]["outcome_counts"].values()), 12)
        self.assertEqual(result["summary"]["memory_count"], len(result["memories"]))
        self.assertGreater(result["summary"]["reflection_count"], 0)

    def test_seed_is_reproducible(self):
        first = ExperimentRunner.from_config(self.CONFIG).run()
        second = ExperimentRunner.from_config(self.CONFIG).run()
        self.assertEqual(first, second)

    def test_runner_routes_forum_text_through_configured_discussion_model(self):
        config = json.loads(json.dumps(self.CONFIG))
        config["discussion_generation"] = {
            "backend": "openai_compatible",
            "model": "test-model",
            "api_key_env": "TEST_DISCUSSION_KEY",
        }
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch.object(
            OpenAICompatibleChatCompletion,
            "__call__",
            side_effect=_fake_discussion_completion,
        ) as complete:
            result = ExperimentRunner.from_config(config).run()

        billed = result["billing"]["summary"]["request_count"]
        reflections = result["summary"]["reflection_count"]
        self.assertEqual(complete.call_count, billed)
        self.assertGreater(reflections, 0)
        self.assertEqual(
            result["experiment"]["model"], "openai_compatible:test-model"
        )
        self.assertEqual(result["summary"]["billing"]["request_count"], billed)
        self.assertTrue(
            all(
                thread["root"]["text"] == "Model-generated forum text."
                and all(
                    comment["text"] == "Model-generated forum text."
                    for comment in thread["comments"]
                )
                for thread in result["threads"]
            )
        )

    def test_mpnet_mode_generates_and_batches_standardized_stance_answers(self):
        class FakeSemanticScorer:
            name = "mpnet_cosine:test"
            requires_generated_statement = True

            def __init__(self):
                self.batches = []

            def score_many(self, items):
                self.batches.append(list(items))
                return [0.25] * len(items)

            def score_many_records(self, items):
                self.batches.append(list(items))
                return [
                    {
                        "raw": 0.25,
                        "direction": 0.25,
                        "direction_label": "conservative",
                        "intensity": 0.25,
                        "intensity_label": "moderate",
                        "score": 0.25,
                    }
                    for _ in items
                ]

        config = json.loads(json.dumps(self.CONFIG))
        config["discussion_generation"] = {
            "backend": "openai_compatible",
            "model": "test-model",
            "api_key_env": "TEST_DISCUSSION_KEY",
        }
        config["stance_measurement"] = {"backend": "mpnet", "model": "test"}
        scorer = FakeSemanticScorer()
        with patch.dict(os.environ, {"TEST_DISCUSSION_KEY": "secret"}), patch(
            "agent_agora.experiments.runner.make_stance_scorer",
            return_value=scorer,
        ), patch.object(
            OpenAICompatibleChatCompletion,
            "__call__",
            side_effect=_fake_discussion_completion,
        ) as complete:
            result = ExperimentRunner.from_config(config).run()

        billed = result["billing"]["summary"]["request_count"]
        self.assertEqual(complete.call_count, billed)
        self.assertGreater(result["summary"]["reflection_count"], 0)
        full_batches = [batch for batch in scorer.batches if len(batch) == 12]
        self.assertEqual(len(full_batches), 2)
        self.assertGreater(len(scorer.batches), 2)
        self.assertEqual(result["experiment"]["scorer"], "mpnet_cosine:test")
        self.assertTrue(
            all(row["before"] == 0.25 and row["after"] == 0.25 for row in result["measurements"])
        )

    def test_pause_json_roundtrip_and_resume_matches_uninterrupted_run(self):
        uninterrupted = ExperimentRunner.from_config(self.CONFIG).run()
        paused = ExperimentRunner.from_config(self.CONFIG).run(pause_after_rounds=2)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["progress"]["completed_rounds"], 2)

        disk_roundtrip = json.loads(json.dumps(paused))
        resumed = ExperimentRunner.from_config(self.CONFIG).run(checkpoint=disk_roundtrip)
        self.assertEqual(resumed, uninterrupted)

    def test_archives_separate_paused_and_completed_runs(self):
        paused = ExperimentRunner.from_config(self.CONFIG).run(pause_after_rounds=2)
        completed = ExperimentRunner.from_config(self.CONFIG).run()
        with tempfile.TemporaryDirectory() as directory:
            manager = ArchiveManager(Path(directory))
            simulation_id = manager.new_simulation_id()
            paused_dir = manager.save_paused(self.CONFIG, paused, simulation_id)
            completed_dir = manager.save_completed(self.CONFIG, completed, simulation_id)

            self.assertEqual(paused_dir.parent.name, "paused")
            self.assertEqual(completed_dir.parent.name, "completed")
            self.assertRegex(paused_dir.name, re.compile(r"^\d{4}_\d{6}_test_seed11$"))
            self.assertTrue((paused_dir / "checkpoint.json").is_file())
            self.assertTrue((paused_dir / "config.json").is_file())
            self.assertTrue((completed_dir / "result.json").is_file())
            self.assertTrue((completed_dir / "manifest.json").is_file())
            manifest = json.loads((paused_dir / "manifest.json").read_text())
            self.assertEqual(manifest["output_root"], directory)

    def test_web_store_reads_completed_and_paused_archives(self):
        paused = ExperimentRunner.from_config(self.CONFIG).run(pause_after_rounds=2)
        completed = ExperimentRunner.from_config(self.CONFIG).run()
        with tempfile.TemporaryDirectory() as directory:
            manager = ArchiveManager(Path(directory))
            simulation_id = manager.new_simulation_id()
            paused_dir = manager.save_paused(self.CONFIG, paused, simulation_id)
            completed_dir = manager.save_completed(self.CONFIG, completed, simulation_id)
            store = ArchiveStore(Path(directory))

            runs = store.list_runs()
            self.assertEqual({run["status"] for run in runs}, {"paused", "completed"})
            paused_payload = store.load_run("paused", paused_dir.name)
            completed_payload = store.load_run("completed", completed_dir.name)
            self.assertEqual(paused_payload["progress"]["completed_rounds"], 2)
            self.assertEqual(len(completed_payload["threads"]), 2)
            self.assertEqual(completed_payload["status"], "completed")


if __name__ == "__main__":
    unittest.main()
