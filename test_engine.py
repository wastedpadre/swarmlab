import io
import math
import unittest

import torch

from engine import Engine, RADIUS, STEPS


def restore(source, device):
    buffer = io.BytesIO()
    torch.save(source.state_dict(), buffer)
    buffer.seek(0)
    engine = Engine(
        agents=source.agents, device=device, seed=0, batch_size=source.batch_size
    )
    engine.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    return engine


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_only_all_agent_arrival_unlocks_vault(self):
        # Trial 1 has one arrival. Trial 2 has arrivals on different ticks.
        paths = torch.zeros(2, 2, STEPS + 1, 2)
        paths[..., 0] = 0.9
        paths[:, 0, 8, 0] = 0.08
        paths[1, 1, 12, 0] = 0.07
        metrics = Engine._metrics(paths, replay=True)
        self.assertEqual(metrics["success"], 0.5)
        self.assertEqual(metrics["reward"], 0.6875)
        self.assertEqual(metrics["agents"], [
            {"success": 1.0, "reward": 0.875},
            {"success": 0.5, "reward": 0.5},
        ])
        self.assertEqual(metrics["trial"], 2)
        self.assertEqual(metrics["arrived"], [True, True])
        for path, tick in zip(metrics["paths"], (8, 12)):
            self.assertTrue(all(pos == path[tick] for pos in path[tick:]))

    def test_evaluations_are_fresh_and_do_not_affect_learning(self):
        first = Engine(agents=8, seed=5, batch_size=64)
        second = Engine(agents=8, seed=5, batch_size=64)
        self.assertNotEqual(first.evaluate(32)["paths"], first.evaluate(32)["paths"])
        self.assertEqual(first.train_step(), second.train_step())
        self.assertEqual(first.train_step(), second.train_step())

    def test_resume_preserves_optimizer_and_both_data_streams(self):
        engine = Engine(agents=2, batch_size=64)
        engine.train_step()
        engine.evaluate()
        resumed = restore(engine, "cpu")
        self.assertEqual(engine.train_step(), resumed.train_step())
        self.assertEqual(engine.evaluate(), resumed.evaluate())

    def test_controller_learns_and_replay_obeys_physics(self):
        engine = Engine(batch_size=256)
        baseline = engine.evaluate()
        for _ in range(420):
            engine.train_step()
        result = engine.evaluate(1024)
        self.assertLess(baseline["success"], 0.05)
        self.assertGreater(result["success"], 0.90)
        self.assertGreater(result["reward"], baseline["reward"] + 0.5)
        self.assertEqual(len(result["paths"]), engine.agents)
        for path in result["paths"]:
            self.assertEqual(len(path), STEPS + 1)
            self.assertTrue(0.8 <= math.hypot(*path[0]) <= 1)
            self.assertLessEqual(math.hypot(*path[-1]), RADIUS)
            self.assertTrue(all(math.dist(a, b) < 0.15 for a, b in zip(path, path[1:])))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_update_and_cross_device_resume(self):
        cpu = Engine(batch_size=256)
        cpu.train_step()
        gpu = restore(cpu, "cuda")
        self.assertTrue(all(parameter.is_cuda for parameter in gpu.policy.parameters()))
        gpu.train_step()
        self.assertGreater(gpu.evaluate()["reward"], 0)
        restored = restore(gpu, "cpu")
        restored.train_step()
        self.assertEqual(restored.updates, 3)


if __name__ == "__main__":
    unittest.main()
