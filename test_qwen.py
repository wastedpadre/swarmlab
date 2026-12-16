"""Regression tests using the exported flight checkpoint, without a network download."""
from pathlib import Path
import unittest

import torch
from engine import Engine
from imports import read_policy
from qwen_source import DIGEST, TAG


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.sample = Path(__file__).parent / "examples" / "flight-qwen.pt"

    def test_adapter_reloads_for_fresh_evaluation(self):
        saved = torch.load(self.sample, map_location="cpu", weights_only=True)
        self.assertEqual(saved["model"], TAG)
        self.assertEqual(saved["base_digest"], DIGEST)
        state, count = read_policy(self.sample.read_bytes(), ".pt")
        self.assertEqual(count, 5)
        engine = Engine.from_checkpoint(saved)
        self.assertTrue(torch.equal(engine.policy.lora_b, state["lora_b"]))
        self.assertGreaterEqual(engine.evaluate(episodes=2048)["success"], .9)

    def test_lora_learns_without_changing_frozen_qwen(self):
        state, count = read_policy(self.sample.read_bytes(), ".pt")
        engine = Engine(agents=count, seed=42, batch_size=256, qwen=state)
        trainable = dict(engine.policy.named_parameters())
        self.assertEqual(set(trainable), {"lora_a", "lora_b"})
        self.assertEqual(trainable["lora_b"].abs().sum().item(), 0)
        self.assertLess(engine.evaluate()["success"], .05)
        for _ in range(80):
            engine.train_step()
        self.assertGreater(engine.evaluate(episodes=1024)["success"], .9)
        for name, tensor in engine.policy.named_buffers():
            self.assertTrue(torch.equal(tensor, state[name]))
        self.assertGreater(trainable["lora_b"].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
