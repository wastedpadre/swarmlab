"""Use tiny stand-ins and forbid registry traffic throughout these tests."""
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qwen_source as q


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "base"
        self.source = self.root / "input.gguf"
        self.models = self.root / "models"
        self.raw = b"GGUF test data"
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.target = self.cache / f"{self.digest}.gguf"
        self.events = []
        self.enterContext(patch.multiple(q, DIGEST=self.digest, SIZE=len(self.raw), _verified=set()))
        self.enterContext(patch.dict(os.environ, OLLAMA_MODELS=str(self.models)))
        self.download = self.enterContext(patch.object(q, "urlopen", side_effect=AssertionError))

    def test_copy_and_verify_later_inputs(self):
        self.source.write_bytes(self.raw)
        self.assertEqual(q.ensure_base(self.cache, self.events.append, self.source), self.target)
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(self.source.read_bytes(), self.raw)
        with patch.object(q, "_stream", side_effect=AssertionError):
            self.assertEqual(q.ensure_base(self.cache, self.events.append), self.target)
        self.source.write_bytes(b"?" * len(self.raw))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            q.ensure_base(self.cache, self.events.append, self.source)
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_existing_ollama_blob_and_cache_invalidation(self):
        blob = self.models / "blobs" / f"sha256-{self.digest}"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(self.raw)
        self.assertEqual(q.ensure_base(self.cache, self.events.append), blob)
        old = blob.stat().st_mtime_ns
        blob.write_bytes(self.raw[::-1])
        os.utime(blob, ns=(old, old + 1_000_000_000))
        self.mock_response(self.raw)
        self.assertEqual(q.ensure_base(self.cache, self.events.append), self.target)
        self.assertEqual(blob.read_bytes(), self.raw[::-1])
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.download.assert_called_once_with(
            f"https://registry.ollama.ai/v2/huihui_ai/qwen3-abliterated/blobs/sha256:{self.digest}",
            timeout=45,
        )

    def mock_response(self, data):
        self.download.side_effect = None
        self.download.return_value = io.BytesIO(data)

    def test_reject_corruption_without_publishing(self):
        for data in (self.raw[:-1], self.raw[::-1], self.raw + b"x"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.mock_response(data)
                q.ensure_base(self.cache, self.events.append)
            self.assertEqual(list(self.cache.iterdir()), [])

    def test_cancel_before_publish_keeps_input(self):
        self.source.write_bytes(self.raw)

        def interrupt(msg):
            if "100%" in msg:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            q.ensure_base(self.cache, interrupt, self.source)
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(list(self.cache.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
