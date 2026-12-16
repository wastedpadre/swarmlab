"""Loopback-only dashboard and training process. Run with python app.py."""
import argparse
import csv
import hashlib
import io
import os
import socket
import tempfile
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from training import Config, Conflict, Lab
from inbox import Goal
from imports import MAX_BYTES
from qwen_source import TAG, SIZE, DIGEST
from chat_queue import MAX_DATASET
from chat_run import read_report
from review_team import review, roster
import hub as hf

BASE = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    lab = Lab(Path(os.environ.get("SWARMLAB_DATA", BASE / "data")))
    app.state.lab = lab
    app.state.hub = hf.Hub(lab.models.base.parent, lab.models.base)
    try:
        lab.startup()
        app.state.hub.start()
        yield
    finally:
        app.state.hub.close()
        lab.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def local_actions(request: Request, call_next):
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        if request.headers.get("x-swarmlab") != "1" or (
            origin and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return Response(status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    )
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ConnectionError)
def offline(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=502)


@app.exception_handler(KeyError)
@app.exception_handler(ValueError)
@app.exception_handler(Conflict)
def invalid_action(request, exc):
    code = 404 if isinstance(exc, KeyError) else 409 if isinstance(exc, Conflict) else 400
    return JSONResponse({"detail": str(exc.args[0])}, status_code=code)


@app.get("/api/state")
def state(run: int | None = None):
    return app.state.lab.state(run)


class ReviewSheet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answers: dict[str, str] = Field(max_length=40)


@app.get("/api/roster")
def reviewers():
    return roster()


@app.post("/api/roster/review")
def assess(sheet: ReviewSheet):
    return review(sheet.answers)


@app.post("/api/models/settings")
def settings(goal: Goal):
    return app.state.lab.models.configure(goal.model_dump())


@app.post("/api/chat")
async def chat_submit(request: Request, name: str):
    declared = request.headers.get("content-length", "")
    oversize = declared.isdecimal() and int(declared) > MAX_DATASET
    data = bytearray()
    async for chunk in request.stream():
        # Drain an oversize body without keeping it, so the client and any proxy
        # receive the 413 instead of a dropped connection.
        if oversize or len(data) + len(chunk) > MAX_DATASET:
            oversize = True
            data.clear()
            continue
        data.extend(chunk)
    if oversize:
        raise HTTPException(413, "The dataset upload limit is 32 MB.")
    return app.state.lab.chat.submit(name, data)


@app.post("/api/chat/{jid}/pause")
def chat_pause(jid: int):
    app.state.lab.chat.pause(jid)
    return {"id": jid}


@app.post("/api/chat/{jid}/resume")
def chat_resume(jid: int):
    app.state.lab.chat.resume(jid)
    return {"id": jid}


@app.get("/api/chat/{jid}/{kind}")
def chat_export(jid: int, kind: str):
    files = {"report": "job.json", "dataset": "dataset.jsonl", "adapter": "adapter.zip"}
    if kind not in files:
        raise KeyError("Unknown export")
    queue = app.state.lab.chat
    path = queue.directory(jid) / files[kind]
    if kind == "report":
        return Response(read_report(path.parent), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="swarm-{jid}-job.json"'})
    if not path.is_file() or (kind == "adapter" and not queue.report(jid)["download"]):
        raise KeyError("Export unavailable")
    return FileResponse(path, filename=f"swarm-{jid}-{files[kind]}")


@app.post("/api/models/qwen")
def queue_qwen():
    return app.state.lab.models.submit_qwen()


@app.post("/api/models")
async def upload(request: Request, name: str):
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "The policy upload limit is 4 MiB.")
        payload.extend(chunk)
    return app.state.lab.models.submit(name, bytes(payload))


@app.post("/api/models/gguf")
async def upload_gguf(request: Request, name: str):
    if not name.lower().endswith(".gguf") or request.headers.get("content-length") != str(SIZE):
        raise ValueError(f"Choose the exact {SIZE:,}-byte GGUF for {TAG}.")
    models = app.state.lab.models
    if models.uploading:
        raise Conflict("A GGUF is already uploading. Wait for verification to finish.")
    models.base.mkdir(exist_ok=True)
    base = models.base / f"{DIGEST}.gguf"
    digest = hashlib.sha256()
    temp = tempfile.NamedTemporaryFile(dir=models.base, suffix=".part", delete=False)
    staged = Path(temp.name)
    models.uploading = True
    try:
        with temp:
            async for chunk in request.stream():
                if temp.tell() + len(chunk) > SIZE:
                    raise HTTPException(413, "File too large")
                digest.update(chunk)
                temp.write(chunk)
        if digest.hexdigest() != DIGEST:
            raise ValueError(f"SHA-256 does not match {TAG}.")
        if not base.exists() or base.stat().st_size != SIZE:
            staged.replace(base)
        return models.submit(name, TAG.encode(), source=True)
    except ClientDisconnect:
        return Response(status_code=400)
    finally:
        models.uploading = False
        staged.unlink(missing_ok=True)


@app.get("/api/models/{jid}/ready")
def ready(jid: int):
    filename, weights = app.state.lab.models.download(jid)
    return Response(weights, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.post("/api/runs")
def start(config: Config):
    return {"id": app.state.lab.start(config)}


@app.post("/api/runs/{rid}/pause")
def pause(rid: int):
    app.state.lab.pause(rid)
    return {"id": rid}


@app.post("/api/runs/{rid}/resume")
def resume(rid: int):
    return {"id": app.state.lab.resume(rid)}


@app.get("/api/runs/{rid}/evaluations")
def evaluations(rid: int, before: int | None = None):
    return app.state.lab.points(rid, before=before, limit=50)


@app.get("/api/runs/{rid}/replay/{seq}")
def replay(rid: int, seq: int):
    return app.state.lab.replay(rid, seq)


@app.get("/api/runs/{rid}/checkpoint.pt")
def checkpoint(rid: int):
    weights = app.state.lab.checkpoint(rid)
    if not weights:
        raise HTTPException(409, "Waiting for the first evaluation")
    return Response(weights, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="swarm-{rid:03d}.pt"'})


@app.get("/api/runs/{rid}/results.csv")
def results(rid: int):
    points = app.state.lab.points(rid)
    if not points:
        raise HTTPException(409, "Waiting for the first evaluation")
    output = io.StringIO()
    writer = csv.writer(output)
    keys = ["seq", "step", "episodes", "at", "elapsed", "success", "reward", "rate", "streak", "scheduled"]
    agent_keys = ["success", "reward"]
    writer.writerow(keys + [f"agent_{i+1}_{k}" for i in range(len(points[0]["agents"])) for k in agent_keys])
    for p in reversed(points):
        writer.writerow([p[k] for k in keys] + [a[k] for a in p["agents"] for k in agent_keys])
    return Response(output.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="swarm-{rid:03d}.csv"'})


@app.get("/api/hub/search")
def hub_search(q: str = "", kind: str = "", format: str = "", sort: str = "downloads",
               terms: str = "", cursor: str | None = None):
    return hf.search(q, kind, format, sort, [t for t in terms.split(",") if t], cursor)


@app.get("/api/hub/model/{repo:path}")
def hub_model(repo: str):
    return hf.detail(repo)


class HubDownload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    repo: str = Field(max_length=200)
    files: list[str] = Field(min_length=1, max_length=500)


@app.get("/api/hub/downloads")
def hub_downloads():
    return app.state.hub.snapshot()


@app.post("/api/hub/downloads")
def hub_queue(order: HubDownload):
    return app.state.hub.queue(order.repo, order.files)


@app.post("/api/hub/downloads/{jid}/{action}")
def hub_action(jid: int, action: str):
    if action not in ("pause", "resume", "cancel"):
        raise KeyError("Unknown action")
    getattr(app.state.hub, action)(jid)
    return {"id": jid}


if (BASE / "dist").is_dir():
    app.mount("/", StaticFiles(directory=BASE / "dist", html=True), name="dashboard")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    # Reserve the port before the worker touches the database or CUDA.
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", args.port))
        except OSError:
            if args.open:
                try:
                    with urlopen(url, timeout=3) as res:
                        if b"<title>SwarmLab" in res.read(2048):
                            webbrowser.open(url)
                            raise SystemExit(0)
                except OSError:
                    pass
            raise SystemExit(f"Port {args.port} is unavailable.")
        listener.listen(128)
        if args.open:
            threading.Timer(1, lambda: webbrowser.open(url)).start()
        config = uvicorn.Config(app, host="127.0.0.1", port=args.port, access_log=False)
        uvicorn.Server(config).run(sockets=[listener])
