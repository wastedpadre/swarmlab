import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hardware


def card(name, uuid, cores):
    return SimpleNamespace(name=name, uuid=uuid, multi_processor_count=cores,
                           total_memory=8 * 1024**3, major=8, minor=9)


class HardwareTests(unittest.TestCase):
    def setUp(self):
        self.cards = {
            "cuda:0": card("RTX 4060", "aaaa", 24),
            "cuda:1": card("RTX 5090", "bbbb", 170),
            "cuda:2": card("RTX 5080", "cccc", 84),
        }
        self.enterContext(patch.object(hardware, "_gpus", return_value=self.cards))
        self.smi = self.enterContext(patch.object(subprocess, "check_output"))

    def test_select(self):
        self.assertEqual(hardware.resolve(), "cuda:2")
        self.assertEqual(hardware.resolve("cpu"), "cpu")
        self.assertEqual(hardware.resolve("cuda:0"), "cuda:0")
        self.assertEqual(hardware.devices()[0], {
            "id": "cuda:0", "name": "RTX 4060", "totalMb": 8192, "capability": "8.9",
        })
        del self.cards["cuda:2"]
        self.assertEqual(hardware.resolve(), "cuda:1")
        with self.assertRaises(ValueError):
            hardware.resolve("cuda:2")

    def test_cpu_only(self):
        self.cards.clear()
        self.assertEqual(hardware.resolve(), "cpu")
        self.assertEqual([d["id"] for d in hardware.devices()], ["cpu"])
        self.assertEqual(hardware.sample("cpu"), {
            "util": None, "usedMb": None, "temp": None, "power": None,
        })
        self.smi.assert_not_called()

    def test_match_sensor_by_uuid(self):
        self.smi.return_value = "GPU-bbbb, 0, 8, 33, 10\nGPU-AAAA, 97, 1234, 55.6, [N/A]\n"
        self.assertEqual(hardware.sample("cuda:0"), {
            "util": 97, "usedMb": 1234, "temp": 55.6, "power": None,
        })
        self.assertEqual(hardware.sample("cuda:1")["power"], 10)
        self.assertEqual(hardware.sample("cuda:2"), hardware.sample("cpu"))

    def test_missing_sensors(self):
        self.smi.return_value = "GPU-aaaa, NaN, [N/A], [N/A], [N/A]"
        self.assertEqual(hardware.sample("cuda:0"), hardware.sample("cpu"))
        for failure in [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 1.5)]:
            self.smi.side_effect = failure
            self.assertEqual(hardware.sample("cuda:0"), hardware.sample("cpu"))


if __name__ == "__main__":
    unittest.main()
