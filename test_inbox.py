"""Exercise the watched folders and real CPU training without touching the user's runs."""
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import torch

import training
from engine import Engine


EXAMPLE = Path(__file__).with_name("examples") / "swarm-001.pt"
RULE = dict(threshold=70, consecutive=3, trials=128)


class InboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(training.hardware, "_gpus", return_value={}))
        self.start()
        self.lab.models.configure(RULE)
        self.assertIsNone(self.lab.state()["run"])

    def start(self):
        self.lab = training.Lab(self.root)
        self.lab.default["batch"] = 256
        self.lab.startup()
        self.inbox = Path(self.models()["inbox"]).resolve()
        self.ready = Path(self.models()["ready"]).resolve()
        for folder in (self.inbox, self.ready):
            self.assertTrue(folder.is_relative_to(self.root))

    def tearDown(self):
        self.lab.close()

    def models(self):
        return self.lab.state()["models"]

    def wait_job(self, name, status, after=0):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            jobs = self.models()["jobs"]
            for job in jobs:
                if job["name"] == name and job["id"] > after and job["status"] == status:
                    return job
            time.sleep(0.05)
        self.fail(f"Timed out waiting for {name} to be {status}. Jobs: {jobs}")

    def exported(self, job):
        path = (self.ready / job["output"]).resolve()
        self.assertTrue(path.is_relative_to(self.ready))
        return torch.load(path, map_location="cpu", weights_only=True)

    def test_ready_without_training_and_deduplication_across_restart(self):
        original = EXAMPLE.read_bytes()
        source = self.inbox / "learned.pt"
        source.write_bytes(original)
        job = self.wait_job(source.name, "ready")
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(job["step"], 0)
        points = self.lab.points(job["run"])[::-1]
        self.assertEqual([(p["step"], p["streak"]) for p in points], [(0, 1), (0, 2), (0, 3)])
        self.assertNotEqual(self.lab.replay(job["run"], 1)["paths"],
                            self.lab.replay(job["run"], 2)["paths"])
        saved = self.exported(job)
        before = torch.load(EXAMPLE, map_location="cpu", weights_only=True)
        for key, tensor in before["policy"].items():
            self.assertTrue(torch.equal(tensor, saved["policy"][key]))

        self.lab.close()
        (self.inbox / "copy.pt").write_bytes(original)
        self.start()
        self.assertEqual(self.models()["settings"], RULE)
        # A new file acts as a barrier for the restarted watcher.
        (self.inbox / "broken.pt").write_bytes(b"invalid model")
        rejected = self.wait_job("broken.pt", "rejected")
        self.assertTrue(rejected["error"])
        self.assertEqual(len(self.models()["jobs"]), 2)
        self.lab.models.configure({**RULE, "threshold": 75})
        (self.inbox / "recheck.pt").write_bytes(original)
        again = self.wait_job("recheck.pt", "ready")
        self.assertNotEqual(job["run"], again["run"])
        self.assertEqual(again["threshold"], 75)
        self.assertNotEqual(job["output"], again["output"])

    def test_train_raw_weights_and_preserve_queued_snapshot(self):
        first_update, release = Event(), Event()
        original_step = Engine.train_step
        policy = Engine(seed=35).policy.state_dict()
        initial = {}

        def hold_first_update(engine):
            if not first_update.is_set():
                initial.update({k: v.clone() for k, v in engine.policy.state_dict().items()})
                first_update.set()
                release.wait(timeout=35)
            return original_step(engine)

        with patch.object(Engine, "train_step", hold_first_update):
            try:
                torch.save(policy, self.inbox / "new.pth")
                self.assertTrue(first_update.wait(timeout=15), self.models())
                self.assertTrue(all(torch.equal(t, initial[k]) for k, t in policy.items()))
                pending = self.inbox / "pending.pt"
                pending.write_bytes(EXAMPLE.read_bytes())
                queued = self.wait_job(pending.name, "queued")
                pending.write_bytes(b"replaced after acceptance")
            finally:
                release.set()
            trained = self.wait_job("new.pth", "ready")
            self.assertGreater(trained["step"], 0)
            points = self.lab.points(trained["run"])
            self.assertEqual(points[-1]["step"], 0)
            self.assertLess(points[-1]["success"], 0.7)
            self.assertEqual([p["streak"] for p in points[:3]], [3, 2, 1])
            self.assertEqual({p["step"] for p in points[:3]}, {trained["step"]})
            saved = self.exported(trained)
            self.assertTrue(any(not torch.equal(t, saved["policy"][k]) for k, t in policy.items()))
            accepted = self.wait_job(pending.name, "ready")
            self.assertEqual(queued["id"], accepted["id"])
            self.assertEqual(accepted["step"], 0)
            self.wait_job(pending.name, "rejected", after=queued["id"])
            self.assertEqual(pending.read_bytes(), b"replaced after acceptance")


if __name__ == "__main__":
    unittest.main()
