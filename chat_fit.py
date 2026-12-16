"""Assistant-only next-token training on cached Qwen3 final-layer features."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Callable

import torch
from torch.nn import functional as F


RANK = 16
MAX_EPOCHS = 12
PATIENCE = 2
BATCH = 512
SEED = 8719


def _save(path, value):
    temporary = path.with_suffix(".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _check(features):
    """The encoder has already shifted targets and discarded non-assistant positions."""
    target, valid, choices = (features[key] for key in ("target", "valid", "choices"))
    n = target.numel()
    vocab, width = features["output"].shape
    if (target.shape != (n,) or valid.shape != (n,) or choices.shape != (n, 3)
            or target.dtype != torch.long or valid.dtype != torch.bool or choices.dtype != torch.long
            or features["hidden"].shape != (n, width) or features["norm"].shape != (width,)
            or features["ffn"].ndim != 2 or features["ffn"].shape[0] != n):
        raise ValueError("Incompatible assistant token or activation dimensions.")
    if not valid.any() or valid.all():
        raise ValueError("Both training and validation tokens are required.")
    if (target < 0).any() or (target >= vocab).any() or (choices >= vocab).any():
        raise ValueError("Token ID outside the Qwen vocabulary.")
    sizes = (choices >= 0).sum(1)
    # Each task present (2 verdict options, 3 peer options) needs validation decisions.
    tasks = [k for k in (2, 3) if (sizes == k).any()]
    if ((sizes == 1).any() or ((sizes > 0) & ~(choices == target[:, None]).any(1)).any()
            or not tasks or not all((sizes[valid] == k).any() for k in tasks)):
        raise ValueError("Check the verdict and peer token choices in the validation split.")
    signature = hashlib.sha256()
    for tensor in (target, valid, choices):
        signature.update(tensor.numpy().tobytes())
    return signature.hexdigest()


class _Trainer:
    def __init__(self, data, device):
        self.device = torch.device(device)
        self.data = data
        self.dtype = torch.float32
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        # Only the frozen language head and small training tensors stay on the GPU.
        self.output = data["output"].detach().to(self.device, dtype=self.dtype, copy=True)
        self.norm = data["norm"].detach().to(self.device, dtype=torch.float32, copy=True)
        width, inner = self.norm.numel(), data["ffn"].shape[1]
        a = torch.empty(RANK, inner)
        a.uniform_(-inner**-0.5, inner**-0.5, generator=torch.Generator().manual_seed(SEED))
        self.a = torch.nn.Parameter(a.to(self.device))
        self.b = torch.nn.Parameter(torch.zeros(width, RANK, device=self.device))
        self.optimizer = torch.optim.AdamW([self.a, self.b], lr=0.0006, betas=(0.9, 0.95))
        self.training = torch.where(~data["valid"])[0]
        self.validation = torch.where(data["valid"])[0]

    def adapter(self, epoch):
        # Explicit clone prevents CPU training from mutating the previous best snapshot.
        return {"epoch": epoch, "a": self.a.detach().cpu().clone(), "b": self.b.detach().cpu().clone()}

    @torch.no_grad()
    def restore(self, state):
        self.a.copy_(state["a"])
        self.b.copy_(state["b"])
        self.optimizer.load_state_dict(state["optimizer"])

    def _step(self, ids, training):
        def get(key):
            return self.data[key].detach().index_select(0, ids).to(self.device)

        # LoRA alpha equals rank. The cached residual already includes the frozen
        # down projection, so this adds exactly the new low-rank contribution.
        delta = F.linear(F.linear(get("ffn").float(), self.a), self.b)
        state = F.rms_norm(get("hidden").float() + delta, self.norm.shape, self.norm, eps=1e-6)
        logits = F.linear(state.to(self.dtype), self.output)
        target, choices = get("target"), get("choices")
        loss = F.cross_entropy(logits.float(), target, reduction="none")
        if training:
            # Counteract long notes diluting the supervision of one-token decisions.
            weight = 1.0 + 7.0 * (choices >= 0).any(1).float()
            self.optimizer.zero_grad(set_to_none=True)
            ((loss * weight).sum() / weight.sum()).backward()
            torch.nn.utils.clip_grad_norm_([self.a, self.b], 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            return loss.detach().sum(), None

        # Score the annotated decision token among the task's possible first tokens.
        # These restricted logits never replace the full vocabulary in the loss.
        subset = logits.gather(1, choices.clamp_min(0)).masked_fill(choices < 0, -torch.inf)
        prediction = choices.gather(1, subset.argmax(1, keepdim=True)).flatten()
        sizes = (choices >= 0).sum(1)
        group = torch.stack((sizes == 2, sizes == 3))
        counts = torch.stack(((group & (prediction == target)).sum(1), group.sum(1)))
        return loss.sum(), counts

    def measure(self, epoch, training, progress):
        ids = self.validation
        if training:
            generator = torch.Generator().manual_seed(SEED + epoch)
            ids = self.training[torch.randperm(len(self.training), generator=generator)]
        batches = ids.split(BATCH)
        total = torch.zeros((), device=self.device)
        decisions = torch.zeros(2, 2, dtype=torch.long, device=self.device)
        label = "Training" if training else "Validating"
        with torch.set_grad_enabled(training):
            for i, batch in enumerate(batches):
                if i % 8 == 0 or i == len(batches) - 1:
                    progress(f"{label} · Epoch {epoch} · Batch {i+1}/{len(batches)}")
                loss, counts = self._step(batch, training)
                total.add_(loss)
                if counts is not None:
                    decisions.add_(counts)
        mean = total.item() / len(ids)
        if not math.isfinite(mean):
            raise FloatingPointError("Non-finite chat loss. The previous checkpoint was retained.")
        if training:
            return mean
        correct, count = decisions.tolist()
        # A task absent from the dataset has no accuracy.
        return mean, *(c / n if n else None for c, n in zip(correct, count))


def fit(features: dict, device: str, directory: Path, on_epoch: Callable[[dict], None],
        progress: Callable[[str], None]) -> int:
    """Train until validation NLL stalls. Epoch zero is the unmodified model.

    Each directory belongs to one dataset. On resume, committed metrics are
    replayed by epoch number and any incomplete epoch is rerun deterministically.
    The selected checkpoint contains only the two adapter matrices and epoch.
    """
    signature = _check(features)
    directory.mkdir(parents=True, exist_ok=True)
    last = directory / "last.pt"
    selected = directory / "best.pt"
    trainer = _Trainer(features, device)
    history, best = [], None
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Chat tokens or validation split changed since the checkpoint.")
        trainer.restore(state)
        history, best = state["history"], state["best"]
        _save(selected, best)
        for record in history:
            on_epoch(dict(record))

    for epoch in range(len(history), MAX_EPOCHS + 1):
        if best is not None and history[-1]["epoch"] - best["epoch"] >= PATIENCE:
            break
        # A smaller final step curbs swings in the short, one-token decisions.
        for group in trainer.optimizer.param_groups:
            group["lr"] = 0.0006 if epoch <= 8 else 0.00015 if epoch <= 10 else 0.00004
        train_loss = trainer.measure(epoch, True, progress) if epoch > 0 else None
        val_loss, verdict, peer = trainer.measure(epoch, False, progress)
        record = dict(epoch=epoch, trainLoss=train_loss, validationLoss=val_loss,
                      verdictAccuracy=verdict, peerAccuracy=peer)
        history.append(record)
        current = trainer.adapter(epoch)
        if best is None or val_loss < history[best["epoch"]]["validationLoss"]:
            best = current
        # last.pt is authoritative if interrupted before publishing best.pt.
        _save(last, {**current, "optimizer": trainer.optimizer.state_dict(), "history": history,
                     "best": best, "signature": signature})
        if current is best:
            _save(selected, best)
        on_epoch(dict(record))
    return best["epoch"]


@torch.no_grad()
def score_labels(features, checkpoint, device):
    """Count held-out decisions per class using the same precision as validation."""
    choices = features["choices"]
    ids = torch.where(features["valid"] & (choices[:, 0] >= 0))[0]
    options = choices[ids]
    dtype = torch.float32
    if torch.device(device).type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    a, b = (checkpoint[k].to(device) for k in ("a", "b"))
    norm = features["norm"].float().to(device)
    result = {}
    for labels in (("flag", "proceed"), ("pro", "anti", "neutral")):
        keep = (options >= 0).sum(1) == len(labels)
        if not keep.any():
            continue
        tokens = options[keep][0, :len(labels)]
        if not (options[keep, :len(labels)] == tokens).all():
            raise ValueError("Inconsistent label choices across examples.")
        head = features["output"][tokens].to(device, dtype=dtype)
        matrix = torch.zeros((len(labels), len(labels)), dtype=torch.long)
        for batch in ids[keep].split(BATCH):
            hidden = features["hidden"][batch].to(device).float()
            delta = F.linear(F.linear(features["ffn"][batch].to(device).float(), a), b)
            state = F.rms_norm(hidden + delta, norm.shape, norm, eps=1e-6)
            guess = F.linear(state.to(dtype), head).argmax(1).cpu()
            truth = (features["target"][batch, None] == tokens).long().argmax(1)
            matrix += torch.bincount(truth * len(labels) + guess, minlength=len(labels)**2).reshape_as(matrix)
        for name, row in zip(labels, matrix.tolist()):
            result[name] = dict(zip(labels, row))
    return result
