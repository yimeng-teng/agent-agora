import random
import unittest

from agent_agora.experiments import ExperimentRunner
from agent_agora.measurement import classify_outcome
from agent_agora.domain import OpinionOutcome
from agent_agora.personas import PopulationFactory


class PopulationTests(unittest.TestCase):
    def test_population_counts_and_stances(self):
        agents = PopulationFactory(random.Random(7)).create(
            {"liberal_moderate": 2, "conservative_extreme": 1}, ["immigration"]
        )
        self.assertEqual(len(agents), 3)
        self.assertTrue(all(-1 <= agent.stances["immigration"] <= 1 for agent in agents))


class MeasurementTests(unittest.TestCase):
    def test_outcome_classification(self):
        self.assertEqual(classify_outcome(-0.5, -0.2, 0.5), OpinionOutcome.ASSIMILATION)
        self.assertEqual(classify_outcome(-0.5, -0.7, 0.5), OpinionOutcome.CONTRAST)
        self.assertEqual(classify_outcome(-0.5, -0.505, 0.5), OpinionOutcome.NO_CHANGE)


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
        self.assertEqual(sum(result["summary"]["outcome_counts"].values()), 12)
        self.assertEqual(result["summary"]["memory_count"], len(result["memories"]))
        self.assertGreater(result["summary"]["reflection_count"], 0)

    def test_seed_is_reproducible(self):
        first = ExperimentRunner.from_config(self.CONFIG).run()
        second = ExperimentRunner.from_config(self.CONFIG).run()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
