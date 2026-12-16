"""Resolve the pinned, frozen Qwen encoder from local files or the Ollama registry."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Callable
from urllib.request import urlopen


TAG = "huihui_ai/qwen3-abliterated:8b-v2"
DIGEST = "6da140c19a3625dc4e98e57a2d87cab5b5613854402f1f389def4540037541ab"
SIZE = 5027779392
_verified = set()


def _signature(path):
    info = path.stat()
    return (path.resolve(), info.st_size, info.st_mtime_ns, info.st_ino, DIGEST)


def _stream(reader, progress, action, writer=None):
    digest = hashlib.sha256()
    count = 0
    last = monotonic()
    progress(f"{action} · 0%")
    while block := reader.read(4 * 1024 * 1024):
        count += len(block)
        if count > SIZE:
            raise ValueError(f"Base file is larger than the pinned {TAG} model.")
        digest.update(block)
        if writer is not None:
            writer.write(block)
        if monotonic() - last >= 0.5:
            last = monotonic()
            progress(f"{action} · {count * 100 // SIZE}%")
    if count != SIZE or digest.hexdigest() != DIGEST:
        raise ValueError(f"Expected the exact {TAG} GGUF. Size or SHA-256 did not match.")
    progress("Qwen base verified · 100%")


def _verify(path, progress):
    signature = _signature(path)
    if signature in _verified:
        progress("Qwen base already verified")
        return
    if signature[1] != SIZE:
        raise ValueError(f"Expected {SIZE:,} bytes for {TAG}.")
    with path.open("rb") as reader:
        _stream(reader, progress, "Verifying Qwen base")
    if _signature(path) != signature:
        raise ValueError("The base file changed during verification.")
    _verified.add(signature)


def ensure_base(directory: Path, progress: Callable[[str], None], source: Path | None = None) -> Path:
    """A supplied file must match even when the encoder is already cached."""
    target = directory / f"{DIGEST}.gguf"
    cached = target.is_file()
    if source is not None:
        if source.suffix.lower() != ".gguf" or source.stat().st_size != SIZE:
            raise ValueError(f"Expected a {SIZE:,}-byte .gguf file for {TAG}.")
        if cached:
            _verify(source, progress)
    if cached:
        try:
            _verify(target, progress)
            return target
        except ValueError:
            progress("Cached Qwen base did not match. Checking for another copy.")
    if source is None:
        models = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
        blob = models / "blobs" / f"sha256-{DIGEST}"
        if blob.is_file():
            try:
                _verify(blob, progress)
                return blob
            except ValueError:
                progress("Local Ollama blob did not match. Fetching the pinned base.")

    directory.mkdir(parents=True, exist_ok=True)
    url = f"https://registry.ollama.ai/v2/{TAG.split(':')[0]}/blobs/sha256:{DIGEST}"
    action = "Copying Qwen base" if source else "Downloading Qwen base"
    progress(action)
    with (source.open("rb") if source else urlopen(url, timeout=45)) as reader:
        temp = NamedTemporaryFile(dir=directory, suffix=".part", delete=False)
        staged = Path(temp.name)
        try:
            with temp:
                _stream(reader, progress, action, temp)
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
    _verified.add(_signature(target))
    return target
