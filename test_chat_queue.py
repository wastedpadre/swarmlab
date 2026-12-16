"""Verify isolation, restart handling and validation of a locally queued corpus."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
from unittest import TestCase
from unittest.mock import patch

from test_chat_data import sample
from training import Lab, Config, Conflict
from chat_run import write_json


class ChatQueueTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("hardware._gpus", return_value={}))
        self.lab = Lab(self.root)
        self.addCleanup(lambda:self.lab.close())
        self.data = "\n".join(map(json.dumps, sample())).encode()

    def test_jsonl_size_limit(self):
        payload = self.data.ljust(32_000_000, b" ")
        self.lab.chat.submit("limit.jsonl", payload)
        with self.assertRaisesRegex(ValueError, "32 MB"):
            self.lab.chat.submit("oversize.jsonl", payload + b" ")

    def test_inbox_selected_data_and_dedupe(self):
        path = self.lab.models.inbox / "records.jsonl"
        path.write_bytes(self.data)
        with patch("inbox.time.monotonic", side_effect=[1, 3]):
            self.lab.models._scan()
            self.lab.models._scan()
        job, = self.lab.state()["chat"]
        self.assertEqual((job["train"],job["validation"],job["excluded"]), (90,10,20))
        self.assertEqual(path.read_bytes(),self.data)
        self.assertNotIn("General question", (self.root/"chat"/"1"/"dataset.jsonl").read_text())
        self.assertTrue(self.lab.chat.submit("renamed.jsonl",self.data)["duplicate"])
        self.lab.chat.pause(1)
        self.lab.close()
        self.lab = Lab(self.root)
        self.assertFalse(self.lab.chat.dispatch())
        self.lab.chat.resume(1)
        self.assertEqual(self.lab.chat.report(1)["status"], "queued")

    def test_shared_worker_and_restart(self):
        self.lab.chat.submit("swarm.jsonl",self.data)
        directory = self.lab.chat.directory(1)
        job = self.lab.chat.report(1)
        write_json(directory / "job.json",{**job,"status":"training"})
        with patch("chat_queue.run") as run, self.lab.lock:
            self.assertTrue(self.lab.chat.dispatch())
            with self.assertRaises(Conflict):
                self.lab.start(Config())
        self.lab.chat.worker.join(5)
        run.assert_called_once_with(directory,"cpu")

    def test_retry_when_another_reader_blocks_report_replacement(self):
        self.lab.chat.submit("swarm.jsonl", self.data)
        path = self.lab.chat.directory(1) / "job.json"
        replace = os.replace
        calls = []
        def busy_once(src, dst):
            calls.append(dst)
            if len(calls) == 1:
                raise PermissionError("Windows file is open")
            replace(src, dst)
        with patch("chat_run.os.replace", side_effect=busy_once):
            self.lab.chat.pause(1)
        self.assertEqual(calls, [path, path])
        self.assertEqual(self.lab.chat.report(1)["status"], "paused")

    def test_verdict_only_dataset_prepares_without_peer_posts(self):
        from chat_run import prepare
        verdicts = [r for r in sample() if "Round observation:" in r["messages"][-2]["content"]]
        path = self.root / "verdicts.jsonl"
        path.write_text("\n".join(map(json.dumps, verdicts)), encoding="utf-8")
        job = prepare(path, self.root / "prepared" / "1", "cpu")
        self.assertEqual((job["verdict"], job["peer"]), (40, 0))
        self.assertEqual(job["labelCounts"]["validation"]["pro"], 0)
        # Every label of a task that is present must still reach both splits.
        flags = [r for r in verdicts if "Flag" in r["messages"][-1]["content"]]
        path.write_text("\n".join(map(json.dumps, flags)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "flag and proceed labels"):
            prepare(path, self.root / "prepared" / "2", "cpu")

    def test_reject_malformed_or_incomplete_data(self):
        for payload in (b"invalid",json.dumps(sample()[0]).encode()):
            with self.assertRaises(ValueError):
                self.lab.chat.submit("bad.jsonl",payload)
        self.assertFalse(self.lab.chat.jobs())
