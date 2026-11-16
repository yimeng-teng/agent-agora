import json
import random
import re
import tempfile
import unittest
from pathlib import Path

from agent_agora.experiments import ArchiveManager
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

    def test_pause_json_roundtrip_and_resume_matches_uninterrupted_run(self):
        uninterrupted = ExperimentRunner.from_config(self.CONFIG).run()
        paused = ExperimentRunner.from_config(self.CONFIG).run(pause_after_rounds=1)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["progress"]["completed_rounds"], 1)

        disk_roundtrip = json.loads(json.dumps(paused))
        resumed = ExperimentRunner.from_config(self.CONFIG).run(checkpoint=disk_roundtrip)
        self.assertEqual(resumed, uninterrupted)

    def test_archives_separate_paused_and_completed_runs(self):
        paused = ExperimentRunner.from_config(self.CONFIG).run(pause_after_rounds=1)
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


if __name__ == "__main__":
    unittest.main()
