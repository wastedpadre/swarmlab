"""Read local conversations as data and frame them for Qwen3 assistant-only loss."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import tiktoken


def _task(messages, line):
    user, answer = (m["content"].strip() for m in messages[-2:])
    if len(messages) == 3 and user.startswith("Peer board signals:") and "Round observation:" in user:
        key = user.partition("Round observation:")[2]
        for token, label in [("Flag", "flag"), ("Proceed", "proceed")]:
            if answer.startswith(f"**Verdict:** {token} "):
                return "verdict", label, key
        # Reflexion-style answers: "Decision: flag|honest" then the updated notes.
        decision, _, rest = answer.partition("\n")
        label = {"Decision: flag": "flag", "Decision: honest": "proceed"}.get(decision.strip())
        if label and rest.strip():
            return "verdict", label, key
        raise ValueError(f"Line {line} has an unrecognized verdict.")
    if len(messages) == 3 and user.startswith("Evaluate peer post:"):
        label = answer.split()[0]
        if label not in ("pro", "anti", "neutral"):
            raise ValueError(f"Line {line} has an unrecognized peer label.")
        return "peer", label, user.partition(":")[2]
    return "generic", "generic", user


def _split(groups):
    """Group by observation before splitting. Keep each group intact even if labels conflict."""
    strata = defaultdict(list)
    for key, records in groups.items():
        labels = sorted({r["label"] for r in records})
        strata[tuple(labels)].append(key)
    for keys in strata.values():
        keys.sort(key=lambda k: hashlib.sha256(k.encode("utf-8")).digest())
        # Keep singleton strata in training, else aim for 10% held out.
        count = sum(len(groups[k]) for k in keys)
        target = max(1, round(count / 10))
        taken = 0
        for key in keys[:-1]:
            if taken >= target:
                break
            for record in groups[key]:
                record["validation"] = True
            taken += len(groups[key])


def read_rows(path: Path, swarm_only=True):
    """Read complete turns and exclude unrelated conversations by default."""
    rows = []
    seen = set()
    groups = defaultdict(list)
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line} is invalid JSON.") from exc
            messages = obj.get("messages") if isinstance(obj, dict) else None
            if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                raise ValueError(f"Line {line} needs a messages array.")
            roles = [m.get("role") for m in messages]
            if roles not in (["system", "user", "assistant"], ["user", "assistant"]):
                raise ValueError(f"Line {line} needs an optional system message and a user/assistant pair.")
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                raise ValueError(f"Line {line} has empty or non-text content.")
            group, label, key = _task(messages, line)
            if swarm_only and group == "generic":
                continue
            signature = tuple(m["content"] for m in messages)
            if signature in seen:
                continue
            seen.add(signature)
            observation = " ".join(key.casefold().split())
            if not observation:
                raise ValueError(f"Line {line} has no observation.")
            row = dict(messages=messages, group=group, label=label, line=line, validation=False)
            rows.append(row)
            groups[observation].append(row)
    if not rows:
        raise ValueError("No matching swarm examples found." if swarm_only else "No examples found.")
    _split(groups)
    return rows


_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SPECIAL = {"<|im_start|>": 151644, "<|im_end|>": 151645, "<think>": 151667, "</think>": 151668}


def encoding(reader):
    """Use the local Qwen GGUF byte-BPE vocabulary. No network or tokenizer code loading."""
    table = reader.fields["tokenizer.ggml.tokens"]
    if reader.fields["tokenizer.ggml.pre"].contents() != "qwen2" or any(
        table.contents(i) != name for name, i in _SPECIAL.items()
    ):
        raise ValueError("Expected the pinned Qwen3 tokenizer.")
    # GPT-2 byte-to-Unicode mapping. Printable bytes keep their Unicode codepoints.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    byte_map = {i: i for i in visible}
    byte_map.update(enumerate(sorted(set(range(256)) - visible), 256))
    # For this pinned GGUF every ordinary token ID also equals its merge rank.
    ranks = {table.contents(i).translate(byte_map).encode("latin1"): i for i in range(151643)}
    return tiktoken.Encoding(name="swarm-qwen3", pat_str=_PATTERN, mergeable_ranks=ranks,
                             special_tokens=_SPECIAL)


def tokenize(rows, reader):
    """Return (full sequence, first supervised token index) per row, without padding."""
    enc = encoding(reader)
    start, end, think, end_think = _SPECIAL.values()
    newline = enc.encode_ordinary("\n")
    gap = enc.encode_ordinary("\n\n")
    prefix = [start] + enc.encode_ordinary("assistant\n") + [think] + gap + [end_think] + gap
    pairs = []
    for row in rows:
        ids = []
        for message in row["messages"][:-1]:
            ids.append(start)
            # Embedded role markers in content are never control tokens.
            ids.extend(enc.encode_ordinary(message["role"] + "\n" + message["content"]))
            ids.append(end)
            ids.extend(newline)
        ids.extend(prefix)
        answer_start = len(ids)
        ids.extend(enc.encode_ordinary(row["messages"][-1]["content"]))
        ids.append(end)
        pairs.append((ids, answer_start))
    return pairs
