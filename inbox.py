"""Persistent queue for local model drops and adapter exports."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from imports import MAX_BYTES, SUFFIXES, read_policy
from qwen_source import DIGEST, SIZE, TAG
from chat_queue import MAX_DATASET
from review_team import review, roster


class Goal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    threshold: int = Field(default=90, ge=1, le=100)
    consecutive: int = Field(default=3, ge=1, le=30)
    trials: Literal[128, 256, 512, 1024] = 512


class Inbox:
    def __init__(self, lab, root: Path):
        self.lab = lab
        self.db = lab.db
        self.lock = lab.lock
        self.inbox = root.resolve() / "inbox"
        self.ready = root.resolve() / "ready"
        self.base = root.resolve() / "base"
        self.inbox.mkdir(exist_ok=True)
        self.ready.mkdir(exist_ok=True)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS drops (
                id INTEGER PRIMARY KEY, name TEXT, digest TEXT, created INTEGER, goal TEXT,
                status TEXT, payload BLOB, run INTEGER UNIQUE, error TEXT, output TEXT,
                UNIQUE(digest,goal)
            );
            CREATE TABLE IF NOT EXISTS observed (name TEXT PRIMARY KEY, signature TEXT);
        """)
        saved = self.db.execute("SELECT value FROM preferences WHERE key='goal'").fetchone()
        self.goal = Goal.model_validate_json(saved[0]) if saved else Goal()
        self.waiting = {}
        self.seen = dict(self.db.execute("SELECT name,signature FROM observed"))
        self.error = None
        self.preparing = None
        self.uploading = False
        self.progress = None
        self.thread = threading.Thread(target=self._loop, name="Model inbox", daemon=True)

    def configure(self, data):
        goal = Goal.model_validate(data)
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO preferences VALUES ('goal',?)", (goal.model_dump_json(),))
            self.goal = goal
        return goal.model_dump()

    def submit(self, name: str, data: bytes, *, source=False, rejected=None):
        if not name or len(name) > 255 or any(c in name for c in "/\\\0") or not name.isprintable():
            raise ValueError("Use a plain model filename.")
        suffix = Path(name).suffix.lower()
        if not rejected:
            if not source and suffix not in SUFFIXES | {".ollama"}:
                raise ValueError("Choose a .pt, .pth, .safetensors or .ollama file.")
            if not 0 < len(data) <= MAX_BYTES:
                raise ValueError("Upload a nonempty file up to 4 MiB.")
        digest = hashlib.sha256(data).hexdigest()
        if source or (suffix == ".ollama" and data.strip() == TAG.encode()):
            digest = DIGEST
        with self.lock, self.db:
            goal = self.goal.model_dump_json()
            existing = self.db.execute("SELECT id,status FROM drops WHERE digest=? AND goal=?",
                                       (digest, goal)).fetchone()
            if existing:
                if existing[1] == "failed":
                    self.db.execute("UPDATE drops SET status='queued',error=NULL WHERE id=?", (existing[0],))
                    return {"id": existing[0], "duplicate": False}
                return {"id": existing[0], "duplicate": True}
            row = self.db.execute("""
                INSERT INTO drops(name,digest,created,goal,status,payload,error)
                VALUES (?,?,?,?,?,?,?)""", (name, digest, round(time.time()*1000), goal,
                "rejected" if rejected else "queued", None if rejected else data, rejected))
            return {"id": row.lastrowid, "duplicate": False}

    def submit_qwen(self):
        return self.submit("qwen3-8b-v2.ollama", TAG.encode())

    def _progress(self, text):
        if self.lab.closing.is_set():
            raise InterruptedError("Closing")
        self.progress = text

    def _review_sheet(self, name, payload):
        """Run the fixed self-assessment rules without touching the model worker."""
        def unique(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError("Duplicate check in review sheet.")
            return obj

        try:
            answers = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=unique)
            result = review(answers)
        except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
            raise ValueError("Use a UTF-8 JSON object with one response per check.") from exc
        team = roster()
        document = dict(source=name, answers=answers, checks=team["checks"], agents=team["agents"],
                        scope="Offline self-assessment. Evidence is provided by the reviewer.", **result)
        content = json.dumps(document, indent=2, ensure_ascii=False).encode("utf-8")
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", name[:-12])[:50].strip("-") or "sheet"
        filename = f"review-{stem}-{hashlib.sha256(content).hexdigest()[:12]}.json"
        target = self.ready / filename
        if target.exists() or target.is_symlink():
            if not target.is_symlink() and target.is_file() and target.stat().st_size == len(content) and target.read_bytes() == content:
                return
            raise ValueError("The review output path is occupied by another file.")
        temporary = self.ready / f".{secrets.token_hex(12)}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(content)
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _scan(self):
        names = set()
        for path in sorted(self.inbox.iterdir(), key=lambda p: p.name):
            suffix = path.suffix.lower()
            if path.name.startswith(".") or not path.name.isprintable() or suffix in {".tmp", ".partial", ".part", ".crdownload"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            names.add(path.name)
            try:
                st = path.stat()
                signature = f"{st.st_ino}-{st.st_size}-{st.st_mtime_ns}"
                if self.seen.get(path.name) == signature:
                    continue
                pending = self.waiting.get(path.name)
                if not pending or pending[0] != signature:
                    self.waiting[path.name] = (signature, time.monotonic())
                    continue
                if time.monotonic() - pending[1] < 1:
                    continue
                invalid = (path.name + signature).encode()
                if path.name.lower().endswith(".review.json"):
                    try:
                        if not 0 < st.st_size <= 65536:
                            raise ValueError("Choose a review sheet up to 64 KiB.")
                        with path.open("rb") as stream:
                            payload = stream.read(65537)
                        if path.stat().st_mtime_ns != st.st_mtime_ns or len(payload) != st.st_size:
                            continue
                        self._review_sheet(path.name, payload)
                    except ValueError as exc:
                        self.submit(path.name, invalid, rejected=str(exc))
                elif suffix == ".jsonl":
                    try:
                        if not 0 < st.st_size <= MAX_DATASET:
                            raise ValueError("Choose a JSONL file up to 32 MB.")
                        with path.open("rb") as stream:
                            payload = stream.read(MAX_DATASET + 1)
                        if path.stat().st_mtime_ns != st.st_mtime_ns or len(payload) != st.st_size:
                            continue
                        self.lab.chat.submit(path.name, payload)
                    except ValueError as exc:
                        self.submit(path.name, invalid, rejected=str(exc))
                elif suffix == ".gguf":
                    if st.st_size != SIZE:
                        self.submit(path.name, invalid, rejected=f"Expected the {SIZE:,}-byte GGUF for {TAG}.")
                    else:
                        # Accept a GGUF only after snapshotting its exact verified bytes.
                        from qwen_source import ensure_base
                        try:
                            self.base.mkdir(exist_ok=True)
                            ensure_base(self.base, self._progress, path)
                        except ValueError as exc:
                            self.submit(path.name, invalid, rejected=str(exc))
                        else:
                            self.submit(path.name, TAG.encode(), source=True)
                elif suffix not in SUFFIXES | {".ollama"}:
                    self.submit(path.name, invalid, rejected="Expected .pt, .pth, .safetensors, .ollama or Qwen3 GGUF.")
                elif not 0 < st.st_size <= MAX_BYTES:
                    self.submit(path.name, invalid, rejected="Policy files must be nonempty and at most 4 MiB.")
                else:
                    with path.open("rb") as source:
                        payload = source.read(MAX_BYTES+1)
                    if path.stat().st_mtime_ns != st.st_mtime_ns or len(payload) != st.st_size:
                        continue
                    self.submit(path.name, payload)
                self.seen[path.name] = signature
                self.waiting.pop(path.name, None)
                with self.lock, self.db:
                    self.db.execute("INSERT OR REPLACE INTO observed VALUES (?,?)", (path.name, signature))
            except (FileNotFoundError, PermissionError):
                continue
        for name in self.seen.keys() - names:
            with self.lock, self.db:
                self.db.execute("DELETE FROM observed WHERE name=?", (name,))
            del self.seen[name]

    def _dispatch(self):
        from training import Config, Conflict
        if self.lab.chat.dispatch():
            return
        with self.lock:
            if self.lab.active is not None or self.lab.closing.is_set():
                return
            row = self.db.execute("""
                SELECT id,name,payload,goal FROM drops WHERE status='queued' ORDER BY id LIMIT 1
            """).fetchone()
        if not row:
            return
        jid, name, payload, goal = row
        self.preparing = jid
        self.progress = "Checking weights"
        try:
            suffix = Path(name).suffix.lower()
            if suffix in (".ollama", ".gguf"):
                if self.uploading:
                    return
                if payload.strip() != TAG.encode():
                    raise ValueError(f"The supported Ollama tag is {TAG}.")
                from qwen_policy import features
                policy = features(self.base, self.lab.auto, self._progress)
                count = None
            else:
                policy, count = read_policy(payload, suffix)
            qwen = "ffn" in policy
            config = Config(**{**self.lab.default, **json.loads(goal), "seed": secrets.randbelow(2**31),
                               "agents": count or 5})
            initial = io.BytesIO()
            torch.save({"initial": policy}, initial)
            model = {"id": jid, "name": name, "tag": TAG if qwen else None}
            self.lab.start(config, model=model, initial=initial.getvalue())
        except (Conflict, InterruptedError):
            return
        except Exception as exc:
            status = "rejected" if isinstance(exc, ValueError) else "failed"
            with self.lock, self.db:
                self.db.execute("UPDATE drops SET status=?,error=? WHERE id=?",
                                (status, str(exc)[:300] or type(exc).__name__, jid))
        finally:
            self.preparing = None
            self.progress = None

    def _export(self):
        with self.lock:
            links = self.db.execute("SELECT id,name,run FROM drops WHERE status='linked'").fetchall()
        for jid, name, rid in links:
            with self.lock:
                run = self.lab._get(rid)
            if run["status"] != "completed":
                continue
            stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(name).stem)[:65].strip("-") or "policy"
            filename = f"ready-{jid:04d}-{stem}.pt"
            out = self.ready / filename
            weights = self.lab.checkpoint(rid)
            if out.is_symlink() or (out.exists() and (out.stat().st_size != len(weights)
                                                     or out.read_bytes() != weights)):
                filename = f"ready-{jid:04d}-{stem}-{secrets.token_hex(4)}.pt"
                out = self.ready / filename
            if not out.exists():
                temp = self.ready / f".{filename}.{secrets.token_hex(6)}.tmp"
                with temp.open("xb") as f:
                    f.write(weights)
                os.replace(temp, out)
            with self.lock, self.db:
                self.db.execute("UPDATE drops SET status='ready',output=? WHERE id=?", (filename, jid))

    def download(self, jid):
        with self.lock:
            row = self.db.execute("SELECT output,run FROM drops WHERE id=? AND status='ready'", (jid,)).fetchone()
            if not row:
                raise KeyError("No ready model for this job")
            return row[0], self.lab.checkpoint(row[1])

    def _loop(self):
        while not self.lab.closing.is_set():
            issues = []
            for task in (self._export, self._scan, self._dispatch):
                try:
                    task()
                except Exception as exc:
                    if not self.lab.closing.is_set():
                        issues.append(str(exc)[:200])
                        if not self.error:
                            logging.exception("Model inbox error")
            self.error = " · ".join(issues) or None
            self.lab.closing.wait(0.4)

    def snapshot(self, runs):
        by_id = {r["id"]: r for r in runs}
        jobs = []
        for jid, name, created, goal, status, rid, error, output in self.db.execute("""
            SELECT id,name,created,goal,status,run,error,output FROM drops ORDER BY id DESC
        """):
            run = by_id.get(rid, {})
            last = run.get("latest") or {}
            if status == "linked":
                status = run["status"]
                if status == "completed":
                    status = "exporting"
                elif status == "training" and (not run["seq"] or run["streak"]):
                    status = "testing"
            if status == "queued" and jid == self.preparing:
                status = "preparing"
            jobs.append(dict(id=jid, name=name, created=created, status=status, run=rid,
                             error=error or run.get("error"), output=output,
                             success=last.get("success"), step=run.get("step", 0), streak=run.get("streak", 0),
                             progress=self.progress if jid == self.preparing else None, **json.loads(goal)))
        return dict(inbox=str(self.inbox), ready=str(self.ready), settings=self.goal.model_dump(),
                    error=self.error, jobs=jobs)
