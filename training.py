"""One local training worker. Commit metrics and weights as a single checkpoint."""
from __future__ import annotations

import io
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

import hardware
from engine import Engine
from inbox import Inbox
from chat_queue import ChatQueue


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agents: int = Field(default=5, ge=2, le=8)
    seed: int = Field(default=42, ge=0, le=2147483647)
    batch: Literal[256, 1024, 4096, 8192, 32768, 65536, 131072] = 4096
    device: str = Field(default="auto", max_length=24)
    interval: int = Field(default=4, ge=1, le=100)
    trials: Literal[128, 256, 512, 1024] = 512
    threshold: int = Field(default=90, ge=1, le=100)
    consecutive: int = Field(default=3, ge=1, le=30)


class Conflict(Exception):
    pass


def stamp():
    return round(time.time() * 1000)


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


class Lab:
    """Only the worker touches model state. All database operations share one lock."""

    def __init__(self, directory: Path):
        directory.mkdir(exist_ok=True, parents=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(directory / "swarmlab.db", check_same_thread=False)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY, meta TEXT NOT NULL, weights BLOB
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                run INTEGER, seq INTEGER, point TEXT NOT NULL, replay TEXT NOT NULL,
                PRIMARY KEY (run, seq)
            );
        """)
        self.devices = hardware.devices()
        self.auto = hardware.resolve("auto")
        memory = next(d["totalMb"] for d in self.devices if d["id"] == self.auto)
        size = 131072 if memory >= 15000 else 65536 if memory >= 7500 else 8192 if memory else 1024
        self.default = Config(batch=size).model_dump()
        self.active = None
        self.closing = threading.Event()
        self.pause_requested = threading.Event()
        self.worker = None
        self.telemetry = {}
        self.last_view = 0
        self.models = Inbox(self, directory)
        self.chat = ChatQueue(self, directory)
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def _monitor(self):
        while not self.closing.is_set():
            if time.monotonic() - self.last_view > 8:
                self.closing.wait(1)
                continue
            for dev in self.devices:
                try:
                    self.telemetry[dev["id"]] = hardware.sample(dev["id"])
                except Exception:
                    logging.exception("Telemetry unavailable")
            self.closing.wait(2)

    def startup(self):
        with self.lock:
            for run in self._all():
                if run["status"] == "training":
                    self.resume(run["id"], recovering=True)
                    break
            self.models.thread.start()

    def close(self):
        self.closing.set()
        if self.models.thread.is_alive():
            self.models.thread.join()
        self.chat.close()
        if self.worker:
            self.worker.join()
        self.monitor.join(timeout=4)
        with self.lock:
            self.db.close()

    def _all(self):
        return [json.loads(r[0]) for r in self.db.execute("SELECT meta FROM runs ORDER BY id DESC")]

    def _get(self, rid):
        row = self.db.execute("SELECT meta FROM runs WHERE id=?", (rid,)).fetchone()
        if not row:
            raise KeyError("Run not found")
        return json.loads(row[0])

    def _save(self, run):
        self.db.execute("UPDATE runs SET meta=? WHERE id=?", (encode(run), run["id"]))

    def _select(self, requested):
        device = hardware.resolve(requested)
        return next(d for d in self.devices if d["id"] == device)

    def _spawn(self, run):
        self.pause_requested.clear()
        self.active = run["id"]
        self.worker = threading.Thread(target=self._train, args=(run,), daemon=True)
        self.worker.start()
        return run["id"]

    def _check_idle(self):
        if self.chat.current is not None:
            raise Conflict("Pause the active swarm language job before starting another run.")
        if self.closing.is_set() or self.active is not None:
            raise Conflict("Pause the active run before starting another.")

    def start(self, config: Config, *, model=None, initial=None):
        with self.lock:
            self._check_idle()
            device = self._select(config.device)
            with self.db:
                rid = self.db.execute("INSERT INTO runs(meta) VALUES ('{}')").lastrowid
                run = dict(id=rid, status="training", created=stamp(), config=config.model_dump(),
                           device=device, elapsed=0, step=0, seq=0, streak=0, best=0, latest=None,
                           error=None, events=[])
                if model:
                    run["model"] = model
                    self.db.execute("UPDATE runs SET weights=? WHERE id=?", (initial, rid))
                    self.db.execute("UPDATE drops SET status='linked',run=?,payload=NULL WHERE id=?",
                                    (rid, model["id"]))
                    self._event(run, "start", "Testing imported model before training")
                else:
                    self._event(run, "start", f"Training started with {config.agents} agents")
                self._save(run)
            return self._spawn(run)

    def resume(self, rid, recovering=False):
        with self.lock:
            self._check_idle()
            run = self._get(rid)
            if not recovering and run["status"] not in ("paused", "failed"):
                raise Conflict("Only paused or interrupted runs can resume.")
            try:
                run["device"] = self._select(run["config"]["device"])
            except ValueError as exc:
                if not recovering:
                    raise
                self._fail(rid, str(exc))
                return rid
            run.update(status="training", error=None)
            self._event(run, "resume", "Training resumed from checkpoint" if run["seq"] else "Training restarted")
            with self.db:
                self._save(run)
            return self._spawn(run)

    def pause(self, rid):
        with self.lock:
            if self.active != rid or self._get(rid)["status"] != "training":
                raise Conflict("This run is no longer training.")
            self.pause_requested.set()

    @staticmethod
    def _event(run, kind, message):
        run["events"] = [dict(at=stamp(), kind=kind, text=message)] + run["events"][:49]

    def _fail(self, rid, error):
        with self.lock, self.db:
            run = self._get(rid)
            run.update(status="failed", error=error)
            self._event(run, "error", "Training interrupted")
            self._save(run)

    def _train(self, run):
        rid = run["id"]
        engine = None
        try:
            cfg = Config(**run["config"])
            weights = self.checkpoint(rid)
            saved = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True) if weights else {}
            qwen = run.get("model", {}).get("tag")
            options = {"qwen": saved.get("initial", saved.get("policy"))} if qwen else {}
            engine = Engine(agents=cfg.agents, device=run["device"]["id"], seed=cfg.seed,
                            batch_size=cfg.batch, **options)
            if "initial" in saved:
                if not qwen or "lora_a" in saved["initial"]:
                    engine.policy.load_state_dict(saved["initial"])
            elif saved:
                engine.load_state_dict(saved)
            start = time.perf_counter()
            previous_elapsed = run["elapsed"]
            step = run["step"]
            previous = start
            while True:
                # Derive the schedule from the saved step, including after a mid-interval pause.
                pause = self.pause_requested.is_set()
                closing = self.closing.is_set()
                if run["seq"] and (pause or closing) and step == run["step"]:
                    if pause:
                        run["status"] = "paused"
                        self._event(run, "pause", "Training paused")
                        with self.lock, self.db:
                            self._save(run)
                    break
                # An imported candidate must pass every confirmation with identical weights.
                confirming = bool(run.get("model") and run["streak"])
                if run["seq"] and not (pause or closing or confirming):
                    engine.train_step()
                    step += 1
                    if step % cfg.interval:
                        continue
                metrics = engine.evaluate(episodes=cfg.trials)
                now = time.perf_counter()
                rate = round((step - run["step"]) * cfg.batch / max(1e-6, now - previous))
                previous = now
                run["elapsed"] = previous_elapsed + now - start
                self._checkpoint(run, engine, metrics, step, rate)
                if run["status"] != "training":
                    break
        except Exception as exc:
            logging.exception("Run %d interrupted", rid)
            self._fail(rid, str(exc)[:500] or type(exc).__name__)
        finally:
            with self.lock:
                self.active = None
                self.pause_requested.clear()
            del engine
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def _checkpoint(self, run, engine, metrics, step, rate):
        cfg = run["config"]
        success = metrics["success"]
        run["seq"] += 1
        run["step"] = step
        # Off-schedule snapshots are useful replays, but pausing cannot earn extra passes.
        scheduled = (step > 0 or bool(run.get("model"))) and step % cfg["interval"] == 0
        passed = success * 100 >= cfg["threshold"]
        if scheduled:
            run["streak"] = run["streak"] + 1 if passed else 0
        run["best"] = max(run["best"], success)
        point = dict(seq=run["seq"], step=step, episodes=step * cfg["batch"], at=stamp(),
                     elapsed=run["elapsed"], success=success, reward=metrics["reward"],
                     agents=metrics["agents"], rate=rate, streak=run["streak"], scheduled=scheduled)
        run["latest"] = point
        if run["streak"] >= cfg["consecutive"]:
            run["status"] = "completed"
            self._event(run, "pass", f"Eval {run['seq']} · {success:.1%} · {run['streak']}/{cfg['consecutive']} passes")
            self._event(run, "save", "Final checkpoint saved")
            self._event(run, "complete", ("Model ready · No training needed" if step == 0
                                         else "Access verified · Training complete"))
        elif self.pause_requested.is_set():
            run["status"] = "paused"
            self._event(run, "pause", "Training paused · Checkpoint saved")
        elif step == 0 and not passed and run.get("model"):
            self._event(run, "eval", f"Initial test · {success:.1%} · Training started")
        elif step == 0 and not run.get("model"):
            self._event(run, "eval", "Baseline evaluation saved")
        elif scheduled:
            msg = f"Eval {run['seq']} · {success:.1%}"
            if passed:
                msg += f" · {run['streak']}/{cfg['consecutive']} passes"
            else:
                msg += " success"
            self._event(run, "pass" if passed else "eval", msg)
        replay = {key: metrics[key] for key in ("trial", "paths", "arrived")}
        buffer = io.BytesIO()
        torch.save(engine.state_dict(), buffer)
        with self.lock, self.db:
            self.db.execute("INSERT INTO evaluations VALUES (?,?,?,?)",
                            (run["id"], run["seq"], encode(point), encode(replay)))
            self.db.execute("UPDATE runs SET meta=?,weights=? WHERE id=?",
                            (encode(run), buffer.getvalue(), run["id"]))

    def checkpoint(self, rid):
        with self.lock:
            row = self.db.execute("SELECT weights FROM runs WHERE id=?", (rid,)).fetchone()
            if not row:
                raise KeyError("Run not found")
            return row[0]

    def replay(self, rid, seq):
        with self.lock:
            row = self.db.execute("SELECT replay FROM evaluations WHERE run=? AND seq=?", (rid, seq)).fetchone()
            if not row:
                raise KeyError("Evaluation not found")
            return json.loads(row[0])

    def points(self, rid, before=None, limit=None):
        with self.lock:
            self._get(rid)
            rows = self.db.execute(
                "SELECT point FROM evaluations WHERE run=? AND seq<? ORDER BY seq DESC LIMIT ?",
                (rid, before or 2**62, limit or -1))
            return [json.loads(row[0]) for row in rows]

    def state(self, rid=None):
        with self.lock:
            self.last_view = time.monotonic()
            runs = self._all()
            run = self._get(rid or self.active or runs[0]["id"]) if runs or rid else None
            if run and self.pause_requested.is_set() and self.active == run["id"] and run["status"] == "training":
                run["status"] = "pausing"
            points = self.points(run["id"], limit=300)[::-1] if run else []
            return dict(run=run, active=self.active, models=self.models.snapshot(runs),
                        chat=self.chat.jobs(), defaults=self.default, devices=self.devices,
                        auto=self.auto, telemetry=dict(self.telemetry), points=points,
                        runs=[{k: v for k, v in r.items() if k != "events"} for r in runs])
