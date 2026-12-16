"""Exercise input format boundaries without constructing a trainer."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

from safetensors.torch import save
import torch

from imports import MAX_BYTES, read_policy


def serialized(value):
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = Path(__file__).with_name("examples").joinpath("swarm-001.pt").read_bytes()
        cls.source = torch.load(io.BytesIO(cls.example), map_location="cpu", weights_only=True)

    def test_export_and_raw_weights(self):
        expected = self.source["policy"]
        cases = [
            (self.example, ".pt", self.source["agents"]),
            (serialized(expected), ".PTH", None),
            (serialized({"state_dict": expected}), ".pt", None),
            (serialized({"model_state_dict": expected, "agents": 2}), ".pt", 2),
            (save(dict(expected)), ".safetensors", None),
            (save(dict(expected), metadata={"agents": "8"}), ".safetensors", 8),
        ]
        for data, suffix, n in cases:
            with self.subTest(suffix=suffix, agents=n):
                before = torch.get_rng_state()
                weights, agents = read_policy(data, suffix)
                self.assertTrue(torch.equal(torch.get_rng_state(), before))
                self.assertEqual(agents, n)
                self.assertEqual(weights.keys(), expected.keys())
                for key, value in weights.items():
                    self.assertTrue(torch.equal(value, expected[key]))
                    self.assertEqual(value.device.type, "cpu")
                    self.assertFalse(value.requires_grad)

    def test_import_converts_float_values_and_drops_training_state(self):
        policy = {k: v.half() for k, v in self.source["policy"].items()}
        weights, count = read_policy(serialized({
            "policy": policy, "optimizer": "ignored", "updates": 999, "batch_size": -1,
        }), ".pt")
        self.assertIsNone(count)
        self.assertEqual(weights.keys(), policy.keys())
        for key, value in weights.items():
            self.assertEqual(value.dtype, torch.float32)
            self.assertTrue(torch.equal(value, policy[key].float()))

    def test_reject_invalid_weights(self):
        base = self.source["policy"]
        for value in (None, torch.zeros(9), torch.zeros(8, dtype=torch.int64),
                      torch.zeros(8).to_sparse(), torch.full((8,), float("nan")),
                      torch.full((8,), float("inf")), torch.full((8,), 1e100, dtype=torch.float64)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "4.bias"):
                read_policy(serialized({**base, "4.bias": value}), ".pt")
        for model in ({}, {**base, "extra": torch.zeros(2)}, {"policy": base, "agents": True},
                      {"policy": base, "agents": 9}, {"policy": base, "state_dict": base}):
            with self.assertRaises(ValueError):
                read_policy(serialized(model), ".pt")

    def test_reject_invalid_files_before_torch_load(self):
        def archive(extra, compression):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w", compression=compression) as z:
                for name in ("version", "data.pkl", "data/0", extra):
                    z.writestr("archive/" + name, "invalid")
            return stream.getvalue()

        cases = [
            (self.example, ".gguf"), (b"", ".pt"), (b"x" * (MAX_BYTES + 1), ".pth"),
            (b"unreadable", ".pt"), (self.example[:-128], ".pt"), (b"x" * 42, ".safetensors"),
            (archive("constants.pkl", zipfile.ZIP_STORED), ".pt"),
            (archive("data/1", zipfile.ZIP_DEFLATED), ".pt"),
        ]
        with patch("imports.torch.load") as load:
            for payload, suffix in cases:
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    read_policy(payload, suffix)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
