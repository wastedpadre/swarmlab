"""Prepare local-only swarm chat splits and fit a Qwen3 response adapter."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

import torch

import hardware
from chat_data import read_rows
from qwen_source import TAG, DIGEST, ensure_base


_reports = threading.RLock()


def stamp():
    return round(time.time()*1000)


def write_json(path, value):
    # Windows can block a rename while a dashboard poll has the report open.
    content = json.dumps(value, indent=2, allow_nan=False)
    with _reports:
        temp = path.with_suffix(".pending")
        temp.write_text(content, encoding="utf-8")
        for attempt in range(7):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(.01 * 2**attempt)


def read_report(directory):
    with _reports:
        return (directory / "job.json").read_bytes()


def prepare(path: Path, directory: Path, device: str):
    rows = read_rows(path, swarm_only=True)
    classes = Counter((r["validation"], r["label"]) for r in rows)
    # A dataset may hold verdicts, peer posts or both. Every label of each task present
    # must appear in both splits.
    tasks = {"verdict": ("flag", "proceed"), "peer": ("pro", "anti", "neutral")}
    for group in sorted({r["group"] for r in rows}):
        if not all(classes[split, label] for split in (True, False) for label in tasks[group]):
            names = " and ".join(tasks[group])
            raise ValueError(f"The {names} labels each need distinct observations for training and validation.")
    source = path.read_bytes()
    count = sum(bool(s.strip()) for s in source.splitlines())
    directory.mkdir(parents=True, exist_ok=True)
    for name, valid in (("dataset", None), ("train", False), ("validation", True)):
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                if valid is None or row["validation"] == valid:
                    f.write(json.dumps({"messages":row["messages"]},ensure_ascii=False)+"\n")
    manifest = {str(row["line"]): {"split": "validation" if row["validation"] else "train",
                                    "label":row["label"]} for row in rows}
    write_json(directory / "split.json", manifest)
    validation = sum(r["validation"] for r in rows)
    verdict = sum(r["group"]=="verdict" for r in rows)
    job = dict(id=int(directory.name), name=path.name, created=stamp(), updated=stamp(),
               device=device, train=len(rows)-validation, validation=validation,
               excluded=count-len(rows), verdict=verdict, peer=len(rows)-verdict,
               tokens=0,epoch=0,history=[], best=None,error=None,download=False,
               status="queued",progress=0,stage="Waiting for the training worker", model=TAG,
               sha256=hashlib.sha256(source).hexdigest(),baseDigest=DIGEST,
               labelCounts={split:{label:classes[valid,label] for label in
                            ("flag","proceed","pro","anti","neutral")}
                            for valid,split in ((True,"validation"),(False,"train"))})
    write_json(directory / "job.json", job)
    return job


def run(directory: Path, device: str):
    job = json.loads(read_report(directory))
    pause = directory / "pause"

    def update(**kw):
        job.update(kw, updated=stamp())
        write_json(directory / "job.json", job)

    def tick(stage):
        if pause.exists():
            raise InterruptedError()
        update(stage=stage)

    def layer(fraction, stage, tokens):
        update(status="encoding", progress=fraction*.70, stage=stage, tokens=tokens)
        return pause.exists()

    def epoch(record):
        metrics = [r for r in job["history"] if r["epoch"] < record["epoch"]] + [record]
        best = min(metrics, key=lambda r:r["validationLoss"])
        update(epoch=record["epoch"], history=metrics, best=best["epoch"],
               progress=.70+.29*record["epoch"]/MAX_EPOCHS)

    try:
        torch.set_num_threads(min(6, os.cpu_count() or 1))
        update(error=None, status="encoding",stage="Preparing the selected swarm conversations")
        cache = directory / "features.pt"
        if cache.exists():
            features = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
        else:
            from chat_encode import encode
            base = ensure_base(directory.parent.parent / "base", tick)
            rows = read_rows(directory / "dataset.jsonl")
            features = encode(base, rows, device, directory, layer)
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        tick("Preparing the validation baseline")
        update(status="training",progress=max(.7,job["progress"]),
               supervisedTokens=len(features["target"]), validationTokens=int(features["valid"].sum()))
        from chat_fit import fit, MAX_EPOCHS, score_labels
        best = fit(features, device, directory, epoch, tick)
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        update(confusion=score_labels(features, checkpoint, device))
        from chat_export import export
        export(directory, job)
        update(status="ready" if best else "review", progress=1, best=best,
               stage="Best validation checkpoint saved" if best else "No improvement over baseline",
               download=bool(best))
    except InterruptedError:
        update(status="paused", stage="Paused at a recoverable checkpoint")
    except Exception as exc:
        update(status="failed", stage="Training interrupted", error=str(exc)[:500])
        raise
