"""CUDA discovery and best-effort NVIDIA sensor readings for the local worker."""

from functools import cache
import math
import platform
import subprocess
import sys

import torch


@cache
def _gpus():
    """Cache CUDA indices for this process, including CUDA_VISIBLE_DEVICES ordering."""
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except RuntimeError:
        count = 0
    cards = {}
    for index in range(count):
        device = f"cuda:{index}"
        try:
            props = torch.cuda.get_device_properties(index)
            # A visible GPU can still lack compatible kernels in this PyTorch build.
            torch.ones(1, device=device).item()
        except (RuntimeError, AssertionError):
            continue
        cards[device] = props
    return cards


@cache
def _cpu_name():
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "CPU"


def devices():
    entries = [
        {
            "id": device,
            "name": props.name,
            "totalMb": round(props.total_memory / (1024 * 1024)),
            "capability": f"{props.major}.{props.minor}",
        }
        for device, props in _gpus().items()
    ]
    entries.append({"id": "cpu", "name": _cpu_name(), "totalMb": 0, "capability": ""})
    return entries


def resolve(requested="auto"):
    if requested == "cpu":
        return "cpu"
    cards = _gpus()
    if requested != "auto":
        if requested not in cards:
            raise ValueError(f"Compute device unavailable: {requested}")
        return requested

    def priority(device):
        props = cards[device]
        return ("5080" in props.name, props.multi_processor_count, props.major, props.minor, props.total_memory)

    return max(cards, key=priority, default="cpu")


def _number(value):
    try:
        reading = float(value)
        return reading if math.isfinite(reading) else None
    except ValueError:  # nvidia-smi prints [N/A] for individual unsupported sensors.
        return None


def sample(device_id):
    """Read device-wide GPU load, VRAM in MiB, temperature in °C and power in W."""
    readings = dict.fromkeys(("util", "usedMb", "temp", "power"))
    if device_id == "cpu":
        return readings
    props = _gpus().get(device_id)
    if props is None:
        return readings
    uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-").lower()
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, errors="replace", stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=1.5,
        ).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return readings
    # CUDA ordinal and nvidia-smi index can differ. Never guess between cards.
    for row in rows:
        key, *values = (s.strip() for s in row.split(","))
        if len(values) == 4 and (key.lower() == f"gpu-{uuid}" or (not uuid and len(rows) == 1)):
            return dict(zip(readings, map(_number, values)))
    return readings
