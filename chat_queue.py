"""Local swarm-only training queue shared by folder drops and the dashboard."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import hardware
from chat_run import prepare, run, write_json, read_report


MAX_DATASET = 32_000_000
WORKING = ("queued", "encoding", "training")


class ChatQueue:
    def __init__(self, lab, root: Path):
        self.lab = lab
        self.root = root.resolve() / "chat"
        self.root.mkdir(exist_ok=True)
        self.current = None
        self.worker = None
        self.submission_lock = threading.Lock()

    def directory(self, jid):
        directory = self.root / str(int(jid))
        if not (directory / "job.json").is_file():
            raise KeyError("Unknown chat training job")
        return directory

    def report(self, jid):
        return json.loads(read_report(self.directory(jid)))

    def jobs(self):
        result = []
        for path in self.root.glob("*/job.json"):
            if path.parent.name.isdecimal():
                job = self.report(int(path.parent.name))
                job["inbox"] = str(self.lab.models.inbox)
                if job["device"] == self.lab.auto:
                    job["device"] = next(d["name"] for d in self.lab.devices if d["id"] == self.lab.auto)
                result.append(job)
        return sorted(result, key=lambda job: job["id"], reverse=True)

    def submit(self, name, data):
        if (not name.lower().endswith(".jsonl") or len(name) > 255 or not name.isprintable()
                or any(char in name for char in "/\\:")):
            raise ValueError("Use a plain .jsonl filename.")
        if not 0 < len(data) <= MAX_DATASET:
            raise ValueError("Choose a nonempty file of at most 32 MB.")
        digest = hashlib.sha256(data).hexdigest()
        with self.submission_lock:
            jobs = self.jobs()
            for job in jobs:
                if job["sha256"] == digest:
                    return dict(id=job["id"], duplicate=True)
            jid = max((job["id"] for job in jobs), default=0) + 1
            with TemporaryDirectory(dir=self.root) as temp:
                path = Path(temp) / "source.jsonl"
                path.write_bytes(data)
                stage = Path(temp) / str(jid)
                job = prepare(path, stage, self.lab.auto)
                job["name"] = name
                write_json(stage / "job.json", job)
                stage.rename(self.root / str(jid))
            return dict(id=jid, duplicate=False)

    def pause(self, jid):
        with self.lab.lock:
            job = self.report(jid)
            if self.current == jid:
                (self.directory(jid) / "pause").touch()
            elif job["status"] == "queued":
                job.update(status="paused", stage="Paused before training")
                write_json(self.directory(jid) / "job.json", job)
            else:
                raise ValueError("This job is no longer active.")

    def resume(self, jid):
        with self.lab.lock:
            job = self.report(jid)
            if self.current == jid or job["status"] not in ("failed", "paused"):
                raise ValueError("Only paused or interrupted jobs can resume.")
            (self.directory(jid) / "pause").unlink(missing_ok=True)
            job.update(status="queued", stage="Waiting for the training worker", error=None)
            write_json(self.directory(jid) / "job.json", job)

    def dispatch(self):
        with self.lab.lock:
            if self.current is not None:
                return True
            if self.lab.active is not None or self.lab.closing.is_set():
                return False
            job = next((j for j in reversed(self.jobs()) if j["status"] in WORKING), None)
            if not job:
                return False
            self.current = job["id"]
            self.worker = threading.Thread(target=self._execute, args=(self.current,), daemon=True)
            self.worker.start()
            return True

    def _execute(self, jid):
        import torch
        try:
            run(self.directory(jid), self.lab.auto)
        except Exception:
            logging.exception("Chat training failed for job %d", jid)
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            with self.lab.lock:
                self.current = None

    def close(self):
        jid = self.current
        if jid is None:
            return
        marker = self.directory(jid) / "pause"
        manual = marker.exists()
        marker.touch()
        self.worker.join()
        if not manual and self.report(jid)["status"] == "paused":
            self.resume(jid)
