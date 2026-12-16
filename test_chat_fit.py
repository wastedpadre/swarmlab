"""Small CPU-only end-to-end tests of the assistant loss and checkpoint logic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import chat_fit


def fixture():
    positions = torch.arange(320)
    target = positions % 2
    # A third class wins at the baseline when it is among the permitted labels.
    base = torch.zeros(len(target), 10)
    base[:, 2] = 0.01
    base[:, 9] = 1
    inputs = torch.zeros(len(target), 24)
    inputs[:, :12] = (2 * target[:, None] - 1) * 2
    choices = torch.tensor([[0, 1, -1], [0, 1, -1], [0, 1, 2], [0, 1, 2],
                            [-1, -1, -1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]])
    return dict(hidden=base, ffn=inputs, valid=positions >= 256, target=target,
                norm=torch.ones(10), output=torch.eye(10), choices=choices.repeat(40, 1))


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(chat_fit, "BATCH", 32))
        self.features = fixture()

    def run_fit(self, path, records, progress=lambda text: None):
        best = chat_fit.fit(self.features, "cpu", path, records.append, progress)
        state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(best, state["epoch"])
        return state

    def test_full_loss_and_forced_choice_metrics(self):
        before = {k: t.clone() for k, t in self.features.items()}
        metrics = []
        state = self.run_fit(self.root, metrics)
        self.assertEqual((state["a"].shape, state["b"].shape), ((16, 24), (10, 16)))
        self.assertIsNone(metrics[0]["trainLoss"])
        self.assertEqual(metrics[0]["verdictAccuracy"], .5)
        self.assertEqual(metrics[0]["peerAccuracy"], 0)
        self.assertEqual(metrics[-1]["verdictAccuracy"], 1)
        self.assertEqual(metrics[-1]["peerAccuracy"], 1)
        self.assertGreater(state["epoch"], 0)
        self.assertTrue(all(torch.equal(before[k], t) for k, t in self.features.items()))
        # Independently compute plain full-vocabulary CE from the selected adapter.
        hidden = before["hidden"] + before["ffn"] @ state["a"].T @ state["b"].T
        logits = F.rms_norm(hidden, (10,), before["norm"], eps=1e-6) @ before["output"].T
        valid = before["valid"]
        loss = F.cross_entropy(logits[valid], before["target"][valid])
        self.assertAlmostEqual(loss.item(), metrics[state["epoch"]]["validationLoss"], places=5)
        confusion = chat_fit.score_labels(self.features, state, "cpu")
        self.assertEqual(confusion["flag"], {"flag":8,"proceed":0})
        self.assertEqual(confusion["anti"], {"pro":0,"anti":8,"neutral":0})
        self.assertEqual(sum(sum(row.values()) for row in confusion.values()),32)

    def test_verdict_only_dataset_has_no_peer_metrics(self):
        choices = self.features["choices"]
        # Turn every peer decision into an ordinary token: only verdicts remain.
        choices[(choices >= 0).sum(1) == 3] = -1
        metrics = []
        state = self.run_fit(self.root, metrics)
        self.assertTrue(all(m["peerAccuracy"] is None for m in metrics))
        self.assertEqual(metrics[-1]["verdictAccuracy"], 1)
        confusion = chat_fit.score_labels(self.features, state, "cpu")
        self.assertEqual(set(confusion), {"flag", "proceed"})

    def test_resume_incomplete_epoch(self):
        reference = []
        expected = self.run_fit(self.root / "reference", reference)
        partial = []

        def interrupt(stage):
            if "Validating · Epoch 2" in stage:
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            self.run_fit(self.root, partial, interrupt)
        self.assertEqual([r["epoch"] for r in partial], [0, 1])
        resumed = []
        state = self.run_fit(self.root, resumed)
        self.assertEqual(reference, resumed)
        for key in ("a", "b"):
            self.assertTrue(torch.equal(expected[key], state[key]))
        self.features["target"][4] = 1
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_fit(self.root, [])

    def test_no_improvement_keeps_base(self):
        self.features["ffn"].zero_()
        history = []
        state = self.run_fit(self.root, history)
        self.assertEqual(state["epoch"], 0)
        self.assertEqual(len(history), chat_fit.PATIENCE + 1)
        self.assertTrue(torch.count_nonzero(state["b"]) == 0)

    def test_invalid_decision(self):
        self.features["target"][-8] = 4
        with self.assertRaisesRegex(ValueError, "choices"):
            self.run_fit(self.root, [])


if __name__ == "__main__":
    unittest.main()
