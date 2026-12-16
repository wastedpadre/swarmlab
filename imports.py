"""Read trusted local weight files for the SwarmLab flight controller."""
from __future__ import annotations

import io
import json
import re
import zipfile

import torch
from safetensors.torch import load as load_safetensors


MAX_BYTES = 4 * 1024 * 1024
SUFFIXES = {".pt", ".pth", ".safetensors"}
_SHAPES = {
    "0.weight": (96, 6), "0.bias": (96,),
    "2.weight": (96, 96), "2.bias": (96,),
    "4.weight": (8, 96), "4.bias": (8,),
}
_FLOATS = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
_RECORD = re.compile(
    r"data/[0-9]+|data\.pkl|byteorder|version|\.format_version|"
    r"\.storage_alignment|\.data/serialization_id"
)


def _check_archive(data: bytes) -> None:
    """Accept the uncompressed ZIP layout written by torch.save, never TorchScript."""
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError("Expected a modern torch.save checkpoint or policy state_dict.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = archive.infolist()
        if not 1 <= len(files) <= 64 or sum(f.file_size for f in files) > MAX_BYTES:
            raise ValueError("Checkpoint exceeds the SwarmLab archive limits.")
        root = files[0].filename.split("/", 1)[0]
        names = set()
        for file in files:
            folder, _, name = file.filename.partition("/")
            if (folder != root or name in names or not _RECORD.fullmatch(name)
                    or file.compress_type != zipfile.ZIP_STORED or file.flag_bits & 1
                    or file.file_size != file.compress_size):
                raise ValueError("Use a torch.save policy state_dict. Packaged code and TorchScript are unsupported.")
            names.add(name)
        if not {"data.pkl", "version", "data/0"} <= names:
            raise ValueError("Incomplete checkpoint. Export the policy with torch.save.")
        if archive.getinfo(f"{root}/data.pkl").file_size > 65536 or archive.testzip():
            raise ValueError("Checkpoint metadata is too large or the file is damaged.")


def _read_torch(data: bytes):
    try:
        _check_archive(data)
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError) as exc:
        raise ValueError("Damaged PyTorch archive. Copy or export the checkpoint again.") from exc
    try:
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Could not read weights. Export a plain PyTorch policy state_dict.") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a SwarmLab checkpoint or policy state_dict.")
    wrappers = [k for k in ("policy", "state_dict", "model_state_dict") if k in checkpoint]
    if len(wrappers) > 1:
        raise ValueError("Multiple policies found. Export one policy state_dict per file.")
    if not wrappers:
        return checkpoint, None
    # Only the swarm size can carry over. Training starts with fresh local settings.
    return checkpoint[wrappers[0]], checkpoint.get("agents")


def _read_safe(data: bytes):
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(65536, len(data) - 8):
        raise ValueError("Invalid or oversized Safetensors header.")
    try:
        weights = load_safetensors(data)
        count = json.loads(data[8:8 + size]).get("__metadata__", {}).get("agents")
    except Exception as exc:
        raise ValueError("Could not read Safetensors weights. Check the model file.") from exc
    # Unlike a PyTorch checkpoint, Safetensors metadata values are strings.
    if count is not None and re.fullmatch("[2-8]", count):
        count = int(count)
    return weights, count


def read_policy(data: bytes, suffix: str) -> tuple[dict[str, torch.Tensor], int | None]:
    """Return detached CPU float32 policy tensors and the optional source swarm size."""
    suffix = suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError("Choose a .pt, .pth or .safetensors SwarmLab policy.")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("The model file must be nonempty and at most 4 MiB.")
    weights, agents = _read_safe(data) if suffix == ".safetensors" else _read_torch(data)
    if agents is not None and (type(agents) is not int or not 2 <= agents <= 8):
        raise ValueError("The model must specify between 2 and 8 agents.")
    shapes = _SHAPES
    if isinstance(weights, dict) and "lora_a" in weights:
        from qwen_policy import SHAPES
        shapes = SHAPES
    if not isinstance(weights, dict) or weights.keys() != shapes.keys():
        raise ValueError("Expected the SwarmLab 6 → 96 → 96 → 8 policy with six weight and bias tensors.")
    output = {}
    for name, shape in shapes.items():
        tensor = weights[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or tensor.is_nested
                or tensor.dtype not in _FLOATS or tuple(tensor.shape) != shape):
            raise ValueError(f"{name} must be a dense floating-point tensor with shape {shape}.")
        value = tensor.detach().to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name} contains non-finite values or exceeds float32 range.")
        output[name] = value
    return output, agents
