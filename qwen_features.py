"""Compute the frozen Qwen3 prefix for the twelve fixed flight observations."""
from collections.abc import Callable
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.nn import functional as F


_AXES = (
    ("local", "position", "x"),
    ("local", "position", "y"),
    ("local", "velocity", "x"),
    ("local", "velocity", "y"),
    ("mean", "velocity", "x"),
    ("mean", "velocity", "y"),
)
PROMPTS = tuple(f"Flight: {group} {field} {axis} {sign}"
                for group, field, axis in _AXES for sign in ("+", "-"))
_LAYERS = 36
_WIDTH = 4096
_FFN = 12288
_HEAD_DIM = 128


def _token_ids(reader):
    """Verify the exact GPT-2 BPE pieces in this GGUF, including space prefixes."""
    tokens = reader.fields["tokenizer.ggml.tokens"]
    ids = {
        "Flight": 45305, ":": 25, " local": 2205, " mean": 3076,
        " position": 2309, " velocity": 15435, " x": 856, " y": 379,
        " +": 488, " -": 481,
    }

    def decode(indices):
        return "".join(tokens.contents(i).replace("\u0120", " ") for i in indices)

    prompts = [[ids["Flight"], ids[":"], ids[" " + group], ids[" " + field],
                ids[" " + axis], ids[" " + sign]]
               for group, field, axis in _AXES for sign in ("+", "-")]
    symbols = list(range(32, 40))
    if tuple(map(decode, prompts)) != PROMPTS or decode(symbols) != "ABCDEFGH":
        raise ValueError("The GGUF vocabulary does not match the SwarmLab flight prompts.")
    return prompts, symbols


def _cuda_decode(data: np.ndarray, kind: str, device: torch.device) -> torch.Tensor:
    """Decode one GGML K-quant matrix. Each block contains 256 weights."""
    packed = torch.from_numpy(data.copy()).to(device)
    if kind == "Q4_K":
        blocks = packed.reshape(-1, 144)
        scale, offset = blocks[:, :4].view(torch.float16).float().unbind(1)
        # Eight pairs of 6-bit scales and minima occupy the next twelve bytes.
        lo, hi, both = blocks[:, 4:16].chunk(3, dim=1)
        sc = torch.cat((lo & 63, (both & 15) | ((lo >> 6) << 4)), dim=1)
        mn = torch.cat((hi & 63, (both >> 4) | ((hi >> 6) << 4)), dim=1)
        q = blocks[:, 16:].reshape(-1, 4, 32)
        q = torch.stack((q & 15, q >> 4), dim=2).reshape(-1, 8, 32)
        weights = q * (sc * scale[:, None])[..., None] - (mn * offset[:, None])[..., None]
    elif kind == "Q6_K":
        blocks = packed.reshape(-1, 210)
        # Two groups of 128 codes, each with four subgroups of 32 codes.
        lo = blocks[:, :128].reshape(-1, 2, 64)
        hi = blocks[:, 128:192].reshape(-1, 2, 32)
        lo = torch.stack((lo & 15, lo >> 4), dim=2).reshape(-1, 2, 4, 32)
        hi = torch.stack([hi >> shift for shift in (0, 2, 4, 6)], dim=2) & 3
        q = (lo | (hi << 4)).to(torch.int8) - 32
        sc = blocks[:, 192:208].view(torch.int8)
        scale = blocks[:, 208:].view(torch.float16).float()
        weights = q.reshape(-1, 16, 16) * (sc * scale)[..., None]
    else:
        raise ValueError(f"Unsupported Qwen3 tensor type {kind}")
    return weights.reshape(data.shape[0], -1)


def _rope(x, cos, sin):
    # Qwen3 GGUF retains the NeoX layout, pairing channels i and i + 64.
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


@torch.no_grad()
def extract(path: Path, device: str, progress: Callable[[str], None]) -> dict[str, torch.Tensor]:
    """Run all decoder blocks, retaining one position per prompt for last-layer LoRA."""
    target = torch.device(device)
    precision = torch.bfloat16 if target.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    progress("Reading Qwen3 tensors and checking flight prompts")
    reader = gguf.GGUFReader(path)
    expected = {
        "general.architecture": "qwen3", "qwen3.block_count": _LAYERS,
        "qwen3.embedding_length": _WIDTH, "qwen3.feed_forward_length": _FFN,
        "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8,
        "qwen3.attention.key_length": _HEAD_DIM, "qwen3.attention.value_length": _HEAD_DIM,
        "tokenizer.ggml.add_bos_token": False,
    }
    for key, value in expected.items():
        if key not in reader.fields or reader.fields[key].contents() != value:
            raise ValueError(f"Unexpected Qwen3 GGUF property {key}.")
    eps = reader.fields["qwen3.attention.layer_norm_rms_epsilon"].contents()
    base = reader.fields["qwen3.rope.freq_base"].contents()
    tensors = {t.name: t for t in reader.tensors}

    def weight(name, rows=None):
        tensor = tensors[name + ".weight"]
        data = tensor.data if rows is None else tensor.data[rows]
        kind = tensor.tensor_type
        if target.type == "cuda" and kind.name in ("Q4_K", "Q6_K") and rows is None:
            return _cuda_decode(data, kind.name, target).to(precision)
        decoded = gguf.quants.dequantize(data, kind)
        if not decoded.flags.writeable:
            decoded = decoded.copy()
        return torch.from_numpy(decoded).to(target)

    ids, symbols = _token_ids(reader)
    batch, length = len(ids), len(ids[0])
    x = weight("token_embd", np.asarray(ids).reshape(-1)).reshape(batch, length, _WIDTH)
    pos = torch.arange(length, device=target, dtype=torch.float32)
    freq = base ** (-torch.arange(0, _HEAD_DIM, 2, device=target, dtype=torch.float32) / _HEAD_DIM)
    phase = torch.outer(pos, freq)
    cos, sin = phase.cos(), phase.sin()

    def linear(y, name):
        # Keep the residual stream, RMSNorm and rotary math in float32.
        return F.linear(y.to(precision), weight(prefix + name).to(precision)).float()

    def norm(y, name):
        return F.rms_norm(y, (y.shape[-1],), weight(prefix + name), eps)

    def heads(y, name):
        return linear(y, name).reshape(batch, length, -1, _HEAD_DIM).transpose(1, 2)

    for block in range(_LAYERS):
        progress(f"Encoding flight prompts · Qwen3 layer {block + 1}/{_LAYERS}")
        prefix = f"blk.{block}."
        inputs = norm(x, "attn_norm")
        q = _rope(norm(heads(inputs, "attn_q"), "attn_q_norm"), cos, sin)
        k = _rope(norm(heads(inputs, "attn_k"), "attn_k_norm"), cos, sin)
        v = heads(inputs, "attn_v")
        # Four query heads share one key/value head. Explicit expansion is small
        # for these six-token prompts and works on both CPU and CUDA.
        attn = F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1), is_causal=True,
        )
        x = x + linear(attn.transpose(1, 2).reshape_as(x), "attn_output")
        if block == _LAYERS - 1:
            x = x[:, -1].contiguous()
        inputs = norm(x, "ffn_norm")
        ffn = F.silu(linear(inputs, "ffn_gate")) * linear(inputs, "ffn_up")
        x = x + linear(ffn, "ffn_down")
    features = {
        "hidden": x.cpu(),
        "ffn": ffn.cpu(),
        "norm": weight("output_norm").cpu(),
        "tokens": weight("output", symbols).cpu(),
    }
    for key, value in features.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite values in Qwen3 features ({key}).")
    return features
