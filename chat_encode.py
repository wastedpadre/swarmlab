"""Cache teacher-forced Qwen3 activations for assistant-only, final-layer LoRA."""
from __future__ import annotations

import os
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from chat_data import tokenize
from qwen_features import _cuda_decode, _rope


def save_atomic(data, path):
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    os.replace(temp, path)


def choices_for(rows, samples):
    """Locate each classification decision before the answer has disclosed its label."""
    result = {}
    for group, labels in (("verdict", ("flag", "proceed")), ("peer", ("pro", "anti", "neutral"))):
        examples = [(i, row["label"], tokens[start:]) for i, (row, (tokens, start))
                    in enumerate(zip(rows, samples)) if row["group"] == group]
        if not examples:
            continue
        position = next((k for k, items in enumerate(zip(*(t for _, _, t in examples)))
                         if len(set(items)) > 1), None)
        if position is None:
            raise ValueError(f"Missing distinct {group} label examples.")
        ids = [{t[position] for _, label, t in examples if label == category} for category in labels]
        if any(len(s) != 1 for s in ids) or len(set.union(*ids)) != len(labels):
            raise ValueError(f"Use a consistent answer prefix before each {group} label.")
        options = [next(iter(s)) for s in ids] + [-1] * (3 - len(labels))
        for i, _, _ in examples:
            result[i] = (position, options)
    return result


@torch.no_grad()
def encode(base: Path, rows, device: str, directory: Path, progress):
    """Keep a layer's matrices on the GPU while streaming length-bucketed samples."""
    target = torch.device(device)
    gpu = target.type == "cuda"
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float32
    reader = gguf.GGUFReader(base)
    tensors = {t.name: t for t in reader.tensors}
    eps = reader.fields["qwen3.attention.layer_norm_rms_epsilon"].contents()
    theta = reader.fields["qwen3.rope.freq_base"].contents()
    assert reader.fields["qwen3.block_count"].contents() == 36
    samples = tokenize(rows, reader)
    decisions = choices_for(rows, samples)
    if len(decisions) != len(rows):
        raise ValueError("Every example must have a supported swarm label.")
    total_tokens = sum(len(seq) for seq, _ in samples)
    if total_tokens > 800_000:
        raise ValueError("The chat corpus exceeds the 800,000-token local cache limit.")
    limit = 12288 if dtype == torch.bfloat16 else 6144
    if gpu and torch.cuda.mem_get_info(target)[0] < 4 * (1 << 30):
        limit = min(limit, 4096)
    ordered = sorted(range(len(samples)), key=lambda i: len(samples[i][0]), reverse=True)
    batches = []
    while ordered:
        width = len(samples[ordered[0]][0]) - 1
        if width > limit:
            raise ValueError(f"Record {rows[ordered[0]]['line']} exceeds the device token budget.")
        count = max(1, limit // width)
        idx = ordered[:count]
        del ordered[:count]
        ids = torch.zeros(len(idx), width, dtype=torch.long)
        labels, valid, choices, positions = [], [], [], []
        for j, i in enumerate(idx):
            seq, start = samples[i]
            ids[j, :len(seq)-1] = torch.tensor(seq[:-1])
            labels.extend(seq[start:])
            length = len(seq) - start
            valid.extend([rows[i]["validation"]] * length)
            positions.extend(range(j*width + start-1, j*width + len(seq)-1))
            offset, options = decisions[i]
            choices.extend([[-1, -1, -1]] * length)
            choices[len(choices) - length + offset] = options
        batches.append((ids, torch.tensor(positions), torch.tensor(labels), torch.tensor(valid), torch.tensor(choices)))

    def weight(name, section=None):
        t = tensors[name + ".weight"]
        a = t.data if section is None else t.data[section]
        typ = t.tensor_type
        if gpu and typ.name in ("Q4_K", "Q6_K"):
            return _cuda_decode(a, typ.name, target).to(dtype)
        return torch.from_numpy(gguf.quants.dequantize(a, typ).copy()).to(device=target, dtype=dtype)

    def embedding():
        all_ids = torch.cat([b[0].flatten() for b in batches])
        unique, indices = torch.unique(all_ids, return_inverse=True)
        values = weight("token_embd", unique.numpy()).cpu()
        return [values[parts].reshape(*b[0].shape, 4096) for b, parts in
                zip(batches, indices.split([item[0].numel() for item in batches]))]

    resume = directory / "layers.pt"
    first = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        hidden, first = state["hidden"], state["next"]
        if [h.shape[:2] for h in hidden] != [b[0].shape for b in batches]:
            first = 0
        del state
    if first == 0:
        progress(0, "Embedding the selected conversations", total_tokens)
        hidden = embedding()
    width = batches[0][0].shape[1]
    angles = torch.outer(torch.arange(width, device=target).float(),
                         theta ** (-torch.arange(0, 128, 2, device=target).float()/128))
    cos_all, sin_all = angles.cos(), angles.sin()
    ffn_last = []

    def layer(block):
        prefix = f"blk.{block}."
        names = ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm",
                 "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")
        weights = {n: weight(prefix+n) for n in names}

        def norm(x, key):
            return F.rms_norm(x.float(), (x.shape[-1],), weights[key].float(), eps).to(dtype)

        def forward(x, select):
            count, length, _ = x.shape
            cos, sin = cos_all[:length], sin_all[:length]
            inputs = norm(x, "attn_norm")

            def heads(key):
                return F.linear(inputs, weights[key]).view(count, length, -1, 128).transpose(1, 2)

            q = _rope(norm(heads("attn_q"), "attn_q_norm").float(), cos, sin).to(dtype)
            k = _rope(norm(heads("attn_k"), "attn_k_norm").float(), cos, sin).to(dtype)
            v = heads("attn_v")
            attn = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=1),
                                                  v.repeat_interleave(4, dim=1), is_causal=True)
            del q, k, v, inputs
            x = x + F.linear(attn.transpose(1, 2).reshape_as(x), weights["attn_output"])
            del attn
            if block == 35:
                x = x.reshape(-1, 4096).index_select(0, select.to(target))
            inputs = norm(x, "ffn_norm")
            ffn = F.silu(F.linear(inputs, weights["ffn_gate"]), inplace=True)
            ffn.mul_(F.linear(inputs, weights["ffn_up"]))
            x = x + F.linear(ffn, weights["ffn_down"])
            if block == 35:
                ffn_last.append(ffn.cpu())
            return x.cpu()

        for j, (_, select, *_) in enumerate(batches):
            hidden[j] = forward(hidden[j].to(target), select)

    for block in range(first, 36):
        if progress(block/37, f"Encoding conversations · Layer {block+1} of 36", total_tokens):
            save_atomic(dict(hidden=hidden, next=block), resume)
            raise InterruptedError()
        layer(block)
        if block in (11, 23):
            save_atomic(dict(hidden=hidden, next=block+1), resume)

    progress(36/37, "Preparing the full Qwen vocabulary", total_tokens)
    size = tensors["output.weight"].data.shape[0]
    head = torch.empty(size, 4096, dtype=dtype)
    for i in range(0, size, 4096):
        head[i:i+4096].copy_(weight("output", slice(i, i+4096)))
    result = dict(hidden=torch.cat(hidden), ffn=torch.cat(ffn_last), norm=weight("output_norm").cpu(),
                  output=head, target=torch.cat([b[2] for b in batches]), valid=torch.cat([b[3] for b in batches]),
                  choices=torch.cat([b[4] for b in batches]))
    save_atomic(result, directory / "features.pt")
    resume.unlink(missing_ok=True)
    return result
