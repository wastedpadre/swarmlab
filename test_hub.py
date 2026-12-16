"""Hub search merging, path safety and resumable, verified downloads, all offline."""
import base64
import hashlib
import io
import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import hub
from qwen_source import DIGEST


def item(rid, tags=(), downloads=0, kind="text-generation"):
    return {"id": rid, "tags": list(tags), "downloads": downloads, "pipeline_tag": kind,
            "likes": 0, "lastModified": "2026-12-01T00:00:00.000Z"}


class SearchTests(unittest.TestCase):
    def test_unions_id_and_tag_matches_and_drops_non_matches(self):
        seen = []

        def fetch(url):
            seen.append(url)
            q = parse_qs(urlsplit(url).query)
            if q.get("filter") == ["uncensored"]:
                # Tagged repo with a plain name, plus a duplicate of an id match.
                return [item("a/plain-name", ["uncensored"], 50), item("b/x-uncensored", [], 10)], \
                    '<https://huggingface.co/api/models?cursor=abc>; rel="next"'
            if q.get("search") == ["uncensored"]:
                return [item("b/x-uncensored", [], 10), item("c/unrelated", [], 99)], ""
            return [], ""

        out = hub.search(terms=["uncensored"], fetch=fetch)
        self.assertEqual([m["id"] for m in out["models"]], ["a/plain-name", "b/x-uncensored"])
        self.assertEqual(out["models"][0]["matched"], ["uncensored"])
        self.assertEqual(len(seen), 2)
        cursor = json.loads(base64.urlsafe_b64decode(out["cursor"]))
        self.assertEqual(list(cursor), ["tag:uncensored"])
        # The next page only refetches queries that had more results.
        seen.clear()
        hub.search(terms=["uncensored"], cursor=out["cursor"], fetch=fetch)
        self.assertEqual(seen, ["https://huggingface.co/api/models?cursor=abc"])

    def test_default_terms_cover_every_term_but_nsfw_tag(self):
        urls = []
        hub.search(fetch=lambda u: urls.append(u) or ([], ""))
        self.assertEqual(len(urls), 2 * len(hub.DEFAULT_TERMS))
        self.assertFalse(any("not-for-all-audiences" in u for u in urls))

    def test_filters_are_passed_through_and_validated(self):
        urls = []
        hub.search(q="qwen", kind="text-to-image", fmt="gguf", sort="likes", terms=["abliterated"],
                   fetch=lambda u: urls.append(u) or ([], ""))
        for u in urls:
            q = parse_qs(urlsplit(u).query)
            self.assertEqual(q["pipeline_tag"], ["text-to-image"])
            self.assertIn("gguf", q["filter"])
            self.assertEqual(q["sort"], ["likes"])
            self.assertEqual(q["search"], ["qwen"])
        for bad in (dict(sort="x"), dict(kind="x"), dict(fmt="x")):
            with self.assertRaises(ValueError):
                hub.search(fetch=lambda u: ([], ""), **bad)

    def test_cursor_cannot_point_off_the_hub(self):
        evil = base64.urlsafe_b64encode(json.dumps({"k": "https://evil.example/api/models?"}).encode())
        with self.assertRaises(ValueError):
            hub.search(cursor=evil.decode(), fetch=lambda u: ([], ""))

    def test_total_outage_raises_but_partial_is_flagged(self):
        def down(url):
            raise OSError("down")
        with self.assertRaises(ConnectionError):
            hub.search(terms=["uncensored"], fetch=down)

        def half(url):
            if "filter" in url:
                raise OSError("down")
            return [item("b/x-uncensored")], ""
        out = hub.search(terms=["uncensored"], fetch=half)
        self.assertTrue(out["partial"])
        self.assertEqual(len(out["models"]), 1)


class PathTests(unittest.TestCase):
    def test_rejects_traversal(self):
        for bad in ("../x", "a/../../x", "/etc/passwd", "C:/x", "a\\b", "", "a//b"):
            with self.assertRaises(ValueError, msg=bad):
                hub.safe_file(bad)
        self.assertEqual(hub.safe_file("Q4/model.gguf").parts, ("Q4", "model.gguf"))
        for bad in ("noslash", "a/b/c", "../b", "a/..", "a/b c"):
            with self.assertRaises(ValueError, msg=bad):
                hub.check_repo(bad)


class FakeResponse(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.payload = b"x" * (3 * hub.CHUNK + 123)
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.ranges = []
        self.files = [{"rfilename": "Q4/m.gguf", "size": len(self.payload),
                       "lfs": {"sha256": self.sha, "size": len(self.payload)}},
                      {"rfilename": "../evil", "size": 1}]

    def fetch(self, url):
        return {"id": "a/b", "sha": "rev1", "siblings": self.files, "tags": ["uncensored"]}, ""

    def opener(self, url, headers, timeout):
        self.assertIn("/a/b/resolve/rev1/Q4/m.gguf", url)
        start = int(headers["Range"][6:-1]) if headers.get("Range") else 0
        self.ranges.append(start)
        return FakeResponse(self.payload[start:], 206 if start else 200)

    def make(self):
        h = hub.Hub(self.root, self.root / "base", fetch=self.fetch, opener=self.opener)
        self.addCleanup(h.close)
        return h

    def wait(self, h, jid, status):
        for _ in range(200):
            job = next(j for j in h.snapshot()["jobs"] if j["id"] == jid)
            if job["status"] == status:
                return job
            time.sleep(0.02)
        self.fail(f"Job stuck at {job['status']}: {job['error']}")

    def test_detail_hides_unsafe_files(self):
        info = hub.detail("a/b", fetch=self.fetch)
        self.assertEqual([f["name"] for f in info["files"]], ["Q4/m.gguf"])
        self.assertFalse(info["training"])

    def test_resumes_partial_file_and_verifies(self):
        h = self.make()
        folder = self.root / "hub" / "a" / "b" / "Q4"
        folder.mkdir(parents=True)
        (folder / "m.gguf.part").write_bytes(self.payload[:1000])
        jid = h.queue("a/b", ["Q4/m.gguf"])["id"]
        h.start()
        self.wait(h, jid, "done")
        self.assertEqual(self.ranges, [1000])
        self.assertEqual((folder / "m.gguf").read_bytes(), self.payload)
        self.assertFalse((folder / "m.gguf.part").exists())

    def test_corrupt_download_fails_and_deletes_part(self):
        self.files[0]["lfs"]["sha256"] = "0" * 64
        h = self.make()
        jid = h.queue("a/b", ["Q4/m.gguf"])["id"]
        h.start()
        job = self.wait(h, jid, "failed")
        self.assertIn("SHA-256", job["error"])
        self.assertFalse(any((self.root / "hub").rglob("*.gguf*")))

    def test_rejects_unlisted_files_and_duplicates(self):
        h = self.make()
        with self.assertRaises(ValueError):
            h.queue("a/b", ["../evil"])
        with self.assertRaises(ValueError):
            h.queue("a/b", ["missing.bin"])
        h.queue("a/b", ["Q4/m.gguf"])
        with self.assertRaises(ValueError):
            h.queue("a/b", ["Q4/m.gguf"])

    def test_pinned_qwen_is_linked_into_base(self):
        self.files[0]["lfs"]["sha256"] = DIGEST
        self.sha = DIGEST
        h = self.make()
        # Patch the digest check: the fake payload cannot hash to the real pin.
        real = hashlib.sha256

        class Pinned:
            def __init__(self, *a):
                self.h = real(*a)

            def update(self, b):
                self.h.update(b)

            def hexdigest(self):
                return DIGEST
        hub.hashlib.sha256 = Pinned
        self.addCleanup(setattr, hub.hashlib, "sha256", real)
        self.assertTrue(hub.detail("a/b", fetch=self.fetch)["training"])
        jid = h.queue("a/b", ["Q4/m.gguf"])["id"]
        h.start()
        self.wait(h, jid, "done")
        self.assertEqual((self.root / "base" / f"{DIGEST}.gguf").read_bytes(), self.payload)

    def test_interrupted_jobs_requeue_after_restart(self):
        h = self.make()
        jid = h.queue("a/b", ["Q4/m.gguf"])["id"]
        ledger = json.loads(h.ledger.read_text())
        ledger[0]["status"] = "downloading"
        h.ledger.write_text(json.dumps(ledger))
        again = self.make()
        self.assertEqual(again.snapshot()["jobs"][0]["status"], "queued")
        again.start()
        self.wait(again, jid, "done")

    def test_token_never_leaves_huggingface(self):
        req = hub.Request("https://huggingface.co/x", headers={"Authorization": "Bearer s"})
        handler = hub._SameHostAuth()
        off = handler.redirect_request(req, None, 302, "", {}, "https://cdn.example.net/blob")
        self.assertIsNone(off.get_header("Authorization"))
        on = handler.redirect_request(req, None, 302, "", {}, "https://huggingface.co/y")
        self.assertEqual(on.get_header("Authorization"), "Bearer s")

    def test_snapshot_never_exposes_token(self):
        import os
        os.environ["HF_TOKEN"] = "hf_secret_value"
        self.addCleanup(os.environ.pop, "HF_TOKEN")
        snap = self.make().snapshot()
        self.assertIs(snap["token"], True)
        self.assertNotIn("hf_secret_value", json.dumps(snap))


if __name__ == "__main__":
    unittest.main()
