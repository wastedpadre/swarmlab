"""Save a portable LoRA pair for Qwen3. No source conversations enter the adapter bundle."""
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import gguf
import torch
from safetensors.torch import save_file

from qwen_source import DIGEST, TAG


def export(directory: Path, job):
    if not job["best"]:
        return
    ckpt = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    a, b = ckpt["a"].float().contiguous(), ckpt["b"].float().contiguous()
    rank = a.size(0)
    if (a.shape != (16, 12288) or b.shape != (4096, 16)
            or not torch.isfinite(a).all() or not torch.isfinite(b).all()
            or ckpt["epoch"] != job["best"]):
        raise ValueError("Inconsistent Qwen3 adapter. Check the selected epoch.")
    folder = directory / "adapter"
    folder.mkdir(exist_ok=True)
    writer = gguf.GGUFWriter(folder / "swarm-lora.gguf", "qwen3")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
    writer.add_name("SwarmLab peer review")
    writer.add_tensor("blk.35.ffn_down.weight.lora_a", a.numpy())
    writer.add_tensor("blk.35.ffn_down.weight.lora_b", b.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    def document(name, data):
        (folder / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    prefix = "base_model.model.model.layers.35.mlp.down_proj."
    save_file({prefix+"lora_A.weight": a, prefix+"lora_B.weight": b},
              folder / "adapter_model.safetensors", metadata={"format":"pt"})
    document("adapter_config.json", {
        "base_model_name_or_path": None, "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": rank, "lora_alpha": rank, "lora_dropout": 0, "inference_mode": True, "bias": "none",
        "target_modules": ["down_proj"], "layers_to_transform": [35], "layers_pattern": "layers",
    })
    document("validation.json", {k: job.get(k) for k in (
        "model","baseDigest","sha256","labelCounts","train","validation","excluded","tokens",
        "supervisedTokens","validationTokens","history","best","confusion")})
    (folder / "README.txt").write_text(
        "SwarmLab peer-review LoRA for " + TAG + "\n"
        "Base GGUF SHA-256 " + DIGEST + "\n\n"
        "Use swarm-lora.gguf with the matching GGUF base and a LoRA-capable llama.cpp runtime.\n"
        "Example command\nllama-cli -m base.gguf --lora swarm-lora.gguf\n\n"
        "The Safetensors pair contains the same matrices in PEFT layout. Supply your own matching "
        "Qwen3 model when loading it. Apply only one copy of the adapter.\n"
        "Use the non-thinking chat template. The two tasks are peer-post classification "
        "and honest-or-flag verdicts with updated notes.\n"
        "The validation loss covers assistant answer tokens. Label accuracies compare the "
        "allowed options at each decision position with the supplied labels. The labels can be noisy.\n"
        "In the confusion matrix each row is a supplied label and columns are predictions.\n"
        "The lowest validation loss determines the selected epoch. This split is used for selection "
        "and is not an independent test set.\n", encoding="utf-8")
    with ZipFile(directory / "adapter.partial", "w", compression=ZIP_DEFLATED) as archive:
        for file in folder.iterdir():
            archive.write(file, arcname=file.name)
    os.replace(directory / "adapter.partial", directory / "adapter.zip")
