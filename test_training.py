"""Test the real worker, SQLite transactions and checkpoint restore with tiny flights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import training


class ScriptedFlight:
    """A successful baseline, a pass, a miss at step four, then successes."""

    def __init__(self, agents, **kwargs):
        self.agents = agents
        self.step = 0

    def train_step(self):
        self.step += 1

    def evaluate(self, episodes):
        success = 0.5 if self.step == 4 else 1.0
        return dict(success=success, reward=success,
                    agents=[dict(success=success, reward=success)] * self.agents,
                    trial=self.step + 1, paths=[[[0.0, 0.0]]] * self.agents,
                    arrived=[True] * self.agents)

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, data):
        self.step = data["step"]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(training.hardware, "_gpus", return_value={}))
        self.enterContext(patch.object(training, "Engine", ScriptedFlight))
        self.cfg = training.Config(device="cpu", batch=256, interval=2, consecutive=2,
                                   threshold=100, agents=3)
        self.lab = training.Lab(self.directory)
        self.addCleanup(lambda: self.lab.close())

    def wait_for_worker(self):
        self.lab.worker.join(timeout=5)
        self.assertFalse(self.lab.worker.is_alive())
        self.assertIsNone(self.lab.active)
        return self.lab.state()["run"]

    def restart(self):
        self.lab.close()
        self.lab = training.Lab(self.directory)
        self.lab.startup()

    def test_consecutive_passes_and_read_only_history(self):
        rid = self.lab.start(self.cfg)
        run = self.wait_for_worker()
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["latest"]["episodes"], 8 * self.cfg.batch)
        self.assertEqual([(p["step"], p["streak"]) for p in self.lab.state()["points"]],
                         [(0, 0), (2, 1), (4, 0), (6, 1), (8, 2)])
        with self.assertRaises(training.Conflict):
            self.lab.resume(rid)
        with self.assertRaises(KeyError):
            self.lab.replay(rid, 6)
        replay = self.lab.replay(rid, 3)
        self.assertEqual(replay["trial"], 5)
        replay["paths"].clear()
        page = self.lab.points(rid, before=5, limit=2)
        self.assertEqual([p["seq"] for p in page], [4, 3])
        page[0]["step"] = -1
        self.lab.start(self.cfg)
        self.wait_for_worker()
        self.restart()
        self.assertIsNone(self.lab.worker)
        self.assertEqual(self.lab.state(rid)["run"], run)
        self.assertEqual(len(self.lab.replay(rid, 3)["paths"]), self.cfg.agents)
        self.assertEqual(self.lab.points(rid)[1]["step"], 6)

    def test_pause_mid_interval_and_resume_after_restart(self):
        blocked, release = Event(), Event()
        original_step = ScriptedFlight.train_step

        def hold_third_step(flight):
            original_step(flight)
            if flight.step == 3:
                blocked.set()
                release.wait(timeout=5)

        with patch.object(ScriptedFlight, "train_step", hold_third_step):
            rid = self.lab.start(self.cfg)
            try:
                self.assertTrue(blocked.wait(timeout=5))
                with self.assertRaises(training.Conflict):
                    self.lab.start(self.cfg)
                self.lab.pause(rid)
                self.assertEqual(self.lab.state()["run"]["status"], "pausing")
            finally:
                release.set()
            run = self.wait_for_worker()
        self.assertEqual(run["status"], "paused")
        self.assertEqual(run["streak"], 1)
        self.assertFalse(run["latest"]["scheduled"])
        self.restart()
        self.assertIsNone(self.lab.worker)
        self.assertEqual(self.lab.state()["run"], run)
        self.lab.resume(rid)
        self.assertEqual(self.wait_for_worker()["status"], "completed")
        self.assertEqual([p["step"] for p in self.lab.state()["points"]], [0, 2, 3, 4, 6, 8])
        self.assertEqual(self.lab.replay(rid, 4)["trial"], 5)

    def test_recover_in_progress_run_on_startup(self):
        original_step = ScriptedFlight.train_step

        def interrupt(flight):
            original_step(flight)
            if flight.step == 3:
                self.lab.closing.set()

        with patch.object(ScriptedFlight, "train_step", interrupt):
            rid = self.lab.start(self.cfg)
            self.assertEqual(self.wait_for_worker()["status"], "training")
        self.restart()
        run = self.wait_for_worker()
        self.assertEqual(run["id"], rid)
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["step"], 8)
        self.assertEqual(self.lab.replay(rid, run["seq"])["trial"], 9)

    def test_failed_evaluation_retries_from_last_committed_checkpoint(self):
        original_evaluate = ScriptedFlight.evaluate

        def broken_replay(flight, episodes):
            result = original_evaluate(flight, episodes)
            if flight.step == 4:
                result["paths"] = [float("nan")]
            return result

        with patch.object(ScriptedFlight, "evaluate", broken_replay), self.assertLogs(level="ERROR"):
            rid = self.lab.start(self.cfg)
            run = self.wait_for_worker()
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["step"], 2)
        self.assertEqual(len(self.lab.points(rid)), 2)
        self.lab.resume(rid)
        self.assertEqual(self.wait_for_worker()["status"], "completed")
        self.assertEqual(self.lab.replay(rid, 3)["trial"], 5)


if __name__ == "__main__":
    unittest.main()
