"""Browse Hugging Face for uncensored models and download their files locally.

Searches run against the public Hub API. A model counts as a match when a chosen
term appears in its repo id or its tags, so tagged repos with plain names are found
too. Downloads resume from partial files, check the Hub's SHA-256 for LFS files and
land under data/hub/<author>/<repo>/. A file that matches SwarmLab's pinned Qwen3
GGUF is also linked into data/base so Models and Training can use it.

An HF token is read only from the HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) environment
variable. It is sent only to huggingface.co and never returned by the API.
"""
import base64
import hashlib
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from qwen_source import DIGEST as PINNED_DIGEST

API = "https://huggingface.co/api/models"
HOST = "huggingface.co"
AGENT = "SwarmLab-Hub/1.0"
# Each term is looked up twice: as a repo-id substring and as a Hub tag.
TERMS = ["uncensored", "abliterated", "unfiltered", "unaligned", "unrestricted",
         "decensored", "heretic", "not-for-all-audiences"]
DEFAULT_TERMS = TERMS[:-1]
SORTS = {"downloads", "likes", "trendingScore", "lastModified", "createdAt"}
KINDS = {
    "text-generation", "image-text-to-text", "text-to-image", "image-to-image",
    "text-to-video", "image-to-video", "text-to-speech", "text-to-audio",
    "automatic-speech-recognition", "any-to-any", "feature-extraction",
    "text-classification", "sentence-similarity", "visual-question-answering",
}
FORMATS = {"gguf", "safetensors", "transformers", "diffusers", "mlx", "onnx", "peft", "lora"}
PAGE = 40
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
CHUNK = 4 * 1024 * 1024


def token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


class _SameHostAuth(HTTPRedirectHandler):
    """Follow CDN redirects but never carry the HF token off huggingface.co."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(newurl).hostname != HOST:
            new.remove_header("Authorization")
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_opener = build_opener(_SameHostAuth)


def _open(url, headers=None, timeout=30):
    req = Request(url, headers={"User-Agent": AGENT, **(headers or {})})
    secret = token()
    if secret and urlsplit(url).hostname == HOST:
        req.add_header("Authorization", f"Bearer {secret}")
    return _opener.open(req, timeout=timeout)


def _get_json(url):
    with _open(url) as res:
        return json.load(res), res.headers.get("Link", "")


def _next(link):
    match = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
    return match.group(1) if match else None


def check_repo(repo):
    if not isinstance(repo, str) or not REPO.match(repo) or ".." in repo:
        raise ValueError("Use a Hugging Face repo id such as author/model.")
    return repo


def safe_file(name):
    path = PurePosixPath(name)
    if (not name or len(name) > 400 or "\\" in name or "//" in name or path.is_absolute()
            or any(p in ("", ".", "..") for p in path.parts) or ":" in name):
        raise ValueError(f"Refusing an unsafe file path: {name!r}")
    return path


def _summary(item, terms):
    tags = item.get("tags") or []
    haystack = item["id"].lower()
    lowered = {t.lower() for t in tags}
    matched = [t for t in terms if t in haystack or t in lowered]
    return {
        "id": item["id"],
        "author": item.get("author") or item["id"].split("/")[0],
        "kind": item.get("pipeline_tag"),
        "library": item.get("library_name"),
        "downloads": item.get("downloads") or 0,
        "likes": item.get("likes") or 0,
        "trending": item.get("trendingScore") or 0,
        "updated": item.get("lastModified"),
        "created": item.get("createdAt"),
        "gated": bool(item.get("gated")),
        "matched": matched,
        "formats": sorted(lowered & FORMATS),
        "base": next((t.split(":", 2)[-1] for t in tags if t.startswith("base_model:")
                      and t.count(":") == 1), None),
        "license": next((t[8:] for t in tags if t.startswith("license:")), None),
    }


def _order(sort):
    keys = {"downloads": "downloads", "likes": "likes", "trendingScore": "trending",
            "lastModified": "updated", "createdAt": "created"}
    key = keys[sort]
    return lambda m: (m[key] or 0) if isinstance(m[key], (int, float)) else (m[key] or "")


def search(q="", kind="", fmt="", sort="downloads", terms=None, cursor=None, fetch=_get_json):
    """Union of id-substring and tag matches for each term, merged and re-sorted."""
    q = (q or "").strip()[:100]
    if sort not in SORTS:
        raise ValueError("Unknown sort order.")
    if kind and kind not in KINDS:
        raise ValueError("Unknown model type.")
    if fmt and fmt not in FORMATS:
        raise ValueError("Unknown file format.")
    terms = [t for t in (terms or DEFAULT_TERMS) if t in TERMS] or DEFAULT_TERMS
    if cursor:
        try:
            urls = json.loads(base64.urlsafe_b64decode(cursor.encode()))
            assert isinstance(urls, dict)
        except Exception:
            raise ValueError("Invalid page cursor.") from None
        for url in urls.values():
            if not isinstance(url, str) or not url.startswith(API + "?"):
                raise ValueError("Invalid page cursor.")
    else:
        urls = {}
        base = [("sort", sort), ("direction", "-1"), ("limit", str(PAGE)), ("full", "false")]
        if kind:
            base.append(("pipeline_tag", kind))
        extra = [("filter", fmt)] if fmt else []
        for term in terms:
            if q:
                # Free text narrows by repo id; the term must be a tag or in the id.
                urls[f"tag:{term}"] = API + "?" + urlencode(base + [("search", q), ("filter", term)] + extra)
            else:
                urls[f"tag:{term}"] = API + "?" + urlencode(base + [("filter", term)] + extra)
                urls[f"id:{term}"] = API + "?" + urlencode(base + [("search", term)] + extra)
        if q:
            urls["id:q"] = API + "?" + urlencode(base + [("search", q)] + extra)
    with ThreadPoolExecutor(max_workers=8) as pool:
        pages = dict(zip(urls, pool.map(lambda u: _safe_fetch(fetch, u), urls.values())))
    found, following, errors = {}, {}, 0
    for key, page in pages.items():
        if page is None:
            errors += 1
            continue
        items, link = page
        for item in items:
            if item.get("private") or item.get("disabled"):
                continue
            summary = _summary(item, terms)
            if summary["matched"]:
                found.setdefault(summary["id"], summary)
        if nxt := _next(link):
            following[key] = nxt
    if errors == len(urls):
        raise ConnectionError("Hugging Face did not respond. Check the internet connection and try again.")
    models = sorted(found.values(), key=_order(sort), reverse=True)
    more = base64.urlsafe_b64encode(json.dumps(following).encode()).decode() if following else None
    return {"models": models, "cursor": more, "partial": errors > 0}


def _safe_fetch(fetch, url):
    try:
        return fetch(url)
    except (OSError, ValueError):
        return None


def detail(repo, fetch=_get_json):
    repo = check_repo(repo)
    try:
        item, _ = fetch(f"{API}/{quote(repo, safe='/')}?blobs=true")
    except HTTPError as e:
        if e.code in (401, 404):
            raise KeyError("That repo is private, gated without a token, or does not exist.") from None
        raise ConnectionError(f"Hugging Face returned HTTP {e.code}. Try again.") from None
    except OSError:
        raise ConnectionError("Hugging Face did not respond. Check the internet connection.") from None
    card = item.get("cardData") or {}
    files = []
    for sib in item.get("siblings") or []:
        name = sib.get("rfilename", "")
        try:
            safe_file(name)
        except ValueError:
            continue
        lfs = sib.get("lfs") or {}
        files.append({
            "name": name,
            "size": sib.get("size") or lfs.get("size") or 0,
            "sha256": lfs.get("sha256"),
            "training": lfs.get("sha256") == PINNED_DIGEST,
        })
    base = card.get("base_model")
    summary = _summary(item, TERMS)
    return {
        **summary,
        "sha": item.get("sha"),
        "license": card.get("license") or summary["license"],
        "base": base if isinstance(base, str) else (base[0] if isinstance(base, list) and base else summary["base"]),
        "tags": [t for t in item.get("tags") or [] if ":" not in t][:40],
        "files": files,
        "size": sum(f["size"] for f in files),
        "training": any(f["training"] for f in files),
        "architecture": (item.get("gguf") or {}).get("architecture")
                        or ((item.get("config") or {}).get("model_type")),
        "url": f"https://huggingface.co/{repo}",
    }


class Hub:
    """One download at a time on its own thread, so training keeps its worker."""

    def __init__(self, root: Path, base: Path, fetch=_get_json, opener=_open):
        self.root = root.resolve() / "hub"
        self.base = base
        self.fetch = fetch
        self.opener = opener
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.cancelled = set()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger = self.root / "downloads.json"
        self.jobs = []
        if self.ledger.is_file():
            try:
                self.jobs = json.loads(self.ledger.read_text("utf-8"))
            except (OSError, ValueError):
                self.jobs = []
        for job in self.jobs:
            if job["status"] in ("downloading", "verifying"):
                job["status"] = "queued"  # Resume after a restart.
            job["speed"] = 0
        self.thread = threading.Thread(target=self._work, name="hub-downloads", daemon=True)

    def start(self):
        self.thread.start()
        self.wake.set()

    def close(self):
        self.stopping.set()
        self.wake.set()
        if self.thread.is_alive():
            self.thread.join(timeout=10)

    def _save(self):
        temp = self.ledger.with_suffix(".tmp")
        temp.write_text(json.dumps(self.jobs, indent=1), "utf-8")
        temp.replace(self.ledger)

    def folder(self, repo):
        return self.root.joinpath(*check_repo(repo).split("/"))

    def snapshot(self):
        with self.lock:
            jobs = [dict(j) for j in reversed(self.jobs)]
        free = shutil.disk_usage(self.root).free
        return {"jobs": jobs, "folder": str(self.root), "token": token() is not None, "free": free}

    def queue(self, repo, names):
        info = detail(repo, self.fetch)
        if info["gated"] and not token():
            raise ValueError("This repo is gated. Accept its terms on huggingface.co and set HF_TOKEN.")
        wanted = set(names or [])
        files = [f for f in info["files"] if f["name"] in wanted]
        if not files or len(files) != len(wanted):
            raise ValueError("Choose files listed for this repo.")
        total = sum(f["size"] for f in files)
        if total + (1 << 30) > shutil.disk_usage(self.root).free:
            raise ValueError("Not enough free disk space for these files plus 1 GB headroom.")
        with self.lock:
            for job in self.jobs:
                if (job["repo"] == info["id"] and job["status"] not in ("done", "cancelled", "failed")
                        and {f["name"] for f in job["files"]} & wanted):
                    raise ValueError("Some of these files are already downloading.")
            jid = max((j["id"] for j in self.jobs), default=0) + 1
            self.jobs.append({
                "id": jid, "repo": info["id"], "revision": info["sha"], "status": "queued",
                "created": int(time.time() * 1000), "total": total, "done": 0, "speed": 0,
                "current": None, "error": None, "training": any(f["training"] for f in files),
                "folder": str(self.folder(info["id"])),
                "files": [{"name": f["name"], "size": f["size"], "sha256": f["sha256"],
                           "done": False} for f in files],
            })
            self._save()
        self.wake.set()
        return {"id": jid}

    def _job(self, jid):
        for job in self.jobs:
            if job["id"] == jid:
                return job
        raise KeyError("Unknown download")

    def pause(self, jid):
        with self.lock:
            job = self._job(jid)
            if job["status"] in ("queued", "downloading", "verifying"):
                self.cancelled.add(jid)
                job["status"] = "paused"
                job["speed"] = 0
                self._save()

    def resume(self, jid):
        with self.lock:
            job = self._job(jid)
            if job["status"] in ("paused", "failed"):
                self.cancelled.discard(jid)
                job["status"], job["error"] = "queued", None
                self._save()
        self.wake.set()

    def cancel(self, jid):
        """Stop and delete partial files. Completed files stay on disk."""
        with self.lock:
            job = self._job(jid)
            if job["status"] == "done":
                raise ValueError("This download already finished. Its files stay on disk.")
            self.cancelled.add(jid)
            job["status"], job["speed"] = "cancelled", 0
            self._save()
        folder = Path(job["folder"])
        for f in job["files"]:
            if not f["done"]:
                part = folder.joinpath(*safe_file(f["name"]).parts).with_name(
                    PurePosixPath(f["name"]).name + ".part")
                for _ in range(20):
                    try:
                        part.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        time.sleep(0.25)  # The worker may still hold it open.

    def _work(self):
        while not self.stopping.is_set():
            self.wake.wait()
            self.wake.clear()
            while not self.stopping.is_set():
                with self.lock:
                    job = next((j for j in self.jobs if j["status"] == "queued"), None)
                    if job is None:
                        break
                    self.cancelled.discard(job["id"])
                    job["status"] = "downloading"
                    self._save()
                try:
                    self._run(job)
                except _Stopped:
                    pass
                except Exception as e:  # Report, then move on to the next job.
                    with self.lock:
                        if job["status"] in ("downloading", "verifying"):
                            job["status"], job["error"], job["speed"] = "failed", _message(e), 0
                            self._save()

    def _alive(self, job):
        if self.stopping.is_set() or job["id"] in self.cancelled:
            raise _Stopped

    def _run(self, job):
        folder = Path(job["folder"])
        prior = sum(f["size"] for f in job["files"] if f["done"])
        for f in job["files"]:
            if f["done"]:
                continue
            target = folder.joinpath(*safe_file(f["name"]).parts)
            if not target.resolve().is_relative_to(self.root):
                raise ValueError("Refusing a path outside the hub folder.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with self.lock:
                job["current"] = f["name"]
            self._fetch(job, f, target, prior)
            prior += f["size"]
            with self.lock:
                f["done"] = True
                job["done"] = prior
                self._save()
            if f["sha256"] == PINNED_DIGEST:
                self._link_base(target)
        with self.lock:
            job["status"], job["current"], job["speed"] = "done", None, 0
            job["done"] = job["total"]
            self._save()

    def _fetch(self, job, f, target, prior):
        part = target.with_name(target.name + ".part")
        url = (f"https://{HOST}/{quote(job['repo'], safe='/')}/resolve/"
               f"{job['revision']}/{quote(f['name'], safe='/')}")
        have = part.stat().st_size if part.exists() else 0
        if f["size"] and have > f["size"]:
            part.unlink()
            have = 0
        if not (f["size"] and have == f["size"]):
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                res = self.opener(url, headers, 60)
            except HTTPError as e:
                if e.code == 416 and have:
                    res = None  # Already complete.
                elif e.code in (401, 403):
                    raise PermissionError("Hugging Face refused the download. Gated repos need HF_TOKEN "
                                          "and accepted terms.") from None
                else:
                    raise
            if res is not None:
                with res:
                    if have and res.status != 206:
                        have = 0  # Server ignored the range; start over.
                    mode = "ab" if have else "wb"
                    count, mark, then = have, have, time.monotonic()
                    with part.open(mode) as out:
                        while block := res.read(CHUNK):
                            self._alive(job)
                            out.write(block)
                            count += len(block)
                            now = time.monotonic()
                            if now - then >= 0.5:
                                with self.lock:
                                    job["done"] = prior + count
                                    job["speed"] = int((count - mark) / (now - then))
                                mark, then = count, now
        size = part.stat().st_size
        if f["size"] and size != f["size"]:
            raise ValueError(f"{f['name']} ended at {size:,} of {f['size']:,} bytes. Resume to continue.")
        if f["sha256"]:
            with self.lock:
                job["status"], job["speed"] = "verifying", 0
            digest = hashlib.sha256()
            with part.open("rb") as reader:
                while block := reader.read(CHUNK):
                    self._alive(job)
                    digest.update(block)
            if digest.hexdigest() != f["sha256"]:
                part.unlink()
                raise ValueError(f"{f['name']} failed its SHA-256 check and was deleted. Resume to retry.")
            with self.lock:
                if job["status"] == "verifying":
                    job["status"] = "downloading"
        part.replace(target)

    def _link_base(self, target):
        """Let Models and Training use a verified copy of the pinned Qwen3 GGUF."""
        self.base.mkdir(parents=True, exist_ok=True)
        dest = self.base / f"{PINNED_DIGEST}.gguf"
        if dest.exists():
            return
        try:
            os.link(target, dest)
        except OSError:
            shutil.copy2(target, dest)


class _Stopped(Exception):
    pass


def _message(e):
    if isinstance(e, HTTPError):
        return f"Hugging Face returned HTTP {e.code}. Resume to retry."
    if isinstance(e, OSError) and not isinstance(e, PermissionError):
        return f"Network or disk error: {e.strerror or e}. Resume to continue."
    return str(e)
