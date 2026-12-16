"""Bake the SwarmLab chat adapter into a new copy of the pinned Qwen3 GGUF."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import struct
import tempfile

import gguf
import numpy as np
import torch

from qwen_source import DIGEST, SIZE, TAG

TARGET = "blk.35.ffn_down.weight"
WIDTH, INNER, RANK = 4096, 12288, 16


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _matrices(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or type(state.get("epoch")) is not int or state["epoch"] < 1:
        raise ValueError("Expected a trained SwarmLab chat checkpoint with a positive epoch.")
    for name, shape in (("a", (RANK, INNER)), ("b", (WIDTH, RANK))):
        x = state.get(name)
        if (not isinstance(x, torch.Tensor) or x.shape != shape or x.layout != torch.strided
                or x.dtype != torch.float32 or not torch.isfinite(x).all()):
            raise ValueError(f"Expected a finite float32 matrix {name} of shape {shape}.")
    return state["a"], state["b"]


def _header(reader, target, delta):
    # Copy the complete metadata and tensor directory byte-for-byte. Only the
    # target type and the offsets of tensors following the wider F16 matrix move.
    header = bytearray(reader.data[:reader.data_offset])
    if reader.endianess != gguf.GGUFEndian.LITTLE or delta % reader.alignment:
        raise ValueError("Unexpected GGUF layout or alignment.")
    for tensor in reader.tensors:
        field = tensor.field
        # Tensor info ends with ggml_type (u32) and offset from the data start (u64).
        pos = field.offset + sum(p.nbytes for p in field.parts[:-2])
        kind, offset = struct.unpack_from("<IQ", header, pos)
        if kind != tensor.tensor_type or offset + reader.data_offset != tensor.data_offset:
            raise ValueError(f"Cannot verify tensor directory entry for {tensor.name}.")
        if tensor.name == TARGET:
            struct.pack_into("<I", header, pos, gguf.GGMLQuantizationType.F16)
        elif tensor.data_offset > target.data_offset:
            struct.pack_into("<Q", header, pos + 4, offset + delta)
    return header


@torch.no_grad()
def _write(reader, path, a, b):
    target = next((t for t in reader.tensors if t.name == TARGET), None)
    if target is None or tuple(target.shape) != (INNER, WIDTH):
        raise ValueError(f"Base model does not have the expected {TARGET}.")
    delta = WIDTH * INNER * 2 - target.n_bytes
    header = _header(reader, target, delta)
    checksum = hashlib.sha256()
    with path.open("wb") as stream:
        def write(block):
            checksum.update(block)
            stream.write(block)

        write(header)
        write(memoryview(reader.data[reader.data_offset:target.data_offset]))
        for start in range(0, WIDTH, 128):
            section = slice(start, start + 128)
            base = gguf.quants.dequantize(target.data[section], target.tensor_type)
            # chat_fit uses alpha == rank. Compute in float32 before rounding once.
            weight = torch.from_numpy(base.astype(np.float32, copy=True))
            weight.addmm_(b[section], a)
            half = weight.half()
            if not torch.isfinite(half).all():
                raise ValueError("Merged weights exceed the finite F16 range.")
            write(half.numpy())
        write(memoryview(reader.data[target.data_offset + target.n_bytes:]))
        stream.flush()
        os.fsync(stream.fileno())
    return checksum.hexdigest(), delta


def _verify(path, reader, digest, delta):
    if path.stat().st_size != reader.data.nbytes + delta or _digest(path) != digest:
        raise OSError("Merged GGUF failed read-back verification.")
    checked = gguf.GGUFReader(path)
    for original, current in zip(reader.tensors, checked.tensors, strict=True):
        dtype = gguf.GGMLQuantizationType.F16 if original.name == TARGET else original.tensor_type
        if (current.name != original.name or current.tensor_type != dtype
                or not np.array_equal(current.shape, original.shape)):
            raise OSError(f"Unexpected tensor after merge: {original.name}")
        if original.name != TARGET and not np.array_equal(original.data, current.data):
            raise OSError(f"Unmodified tensor failed verification: {original.name}")


def merge(base: Path, checkpoint: Path, output: Path) -> str:
    """Publish a verified, standalone GGUF. Return its SHA-256 digest."""
    base, checkpoint, output = Path(base), Path(checkpoint), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.suffix.lower() != ".gguf":
        raise ValueError("Use a .gguf output filename.")
    a, b = _matrices(checkpoint)
    if base.stat().st_size != SIZE or _digest(base) != DIGEST:
        raise ValueError(f"Expected the pinned {TAG} GGUF.")
    reader = gguf.GGUFReader(base)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as temp:
        staged = Path(temp.name)
    try:
        digest, delta = _write(reader, staged, a, b)
        _verify(staged, reader, digest, delta)
        # Never clobber an output created by another process during verification.
        if os.name == "nt":
            os.rename(staged, output)
        else:
            os.link(staged, output)
        return digest
    finally:
        staged.unlink(missing_ok=True)


def write_modelfile(output: Path) -> Path:
    """Create an adjacent Ollama definition with Qwen3's non-thinking chat prefix."""
    output = Path(output)
    if not output.is_file() or not re.fullmatch(r"[a-zA-Z0-9_.-]+\.gguf", output.name, flags=re.I):
        raise ValueError("Use an existing GGUF with a simple filename for the Modelfile.")
    definition = output.with_suffix(".Modelfile")
    with definition.open("x", encoding="utf-8", newline="\n") as f:
        f.write("FROM ./" + output.name + "\n")
        f.write('''TEMPLATE """{{ range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
<think>

</think>

{{ .Response }}"""
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|endoftext|>"
''')
    return definition


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modelfile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    digest = merge(args.base, args.checkpoint, args.output)
    print(f"{digest}  {args.output}")
    if args.modelfile:
        print(write_modelfile(args.output))
