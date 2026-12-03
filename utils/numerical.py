from __future__ import annotations

import torch


def resolve_amp_dtype(training, device):
    name = str(training.get("amp_dtype", "float16"))
    choices = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    if name not in choices:
        raise ValueError("training.amp_dtype must be float16 or bfloat16")
    if training.get("amp", True) and device.type == "cuda" and name == "bfloat16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "BF16 is not supported on this GPU; use training.amp=false for FP32"
                )
    return choices[name]


def nonfinite_fields(output, loss):
    tensors = {
        **{
            k: v
            for k, v in output.items()
            if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.is_complex())
        },
        "loss": loss,
    }
    flags = (
        torch.stack([torch.isfinite(v.detach()).all() for v in tensors.values()])
        .cpu()
        .tolist()
    )
    return [key for key, finite in zip(tensors, flags) if not finite]
