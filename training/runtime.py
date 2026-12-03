from __future__ import annotations

import json

import torch

from utils.numerical import nonfinite_fields


class TrainingNumericalError(FloatingPointError):
    def __init__(self, details):
        self.details = details
        super().__init__(json.dumps(details, allow_nan=False))


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _tensors(child)


def _stats(tensor):
    tensor = tensor.detach()
    finite = torch.isfinite(tensor)
    values = tensor[finite]
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "nonfinite_elements": int((~finite).sum()),
        "max_abs_finite": float(values.to(torch.float64).abs().max())
        if values.numel()
        else None,
    }


def _snapshot(model, device):
    state = {
        "buffers": {
            name: value.detach().clone() for name, value in model.named_buffers()
        },
        "cpu_rng": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    return state


def _restore(model, state, device):
    buffers = dict(model.named_buffers())
    with torch.no_grad():
        for name, value in state["buffers"].items():
            buffers[name].copy_(value)
    torch.set_rng_state(state["cpu_rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"], device)


class _FirstBadModule(Exception):
    def __init__(self, details):
        self.details = details


def _diagnose(model, compute, device, dtype):
    handles = []

    def hook(name):
        def inspect(module, inputs, outputs):
            bad = [
                value
                for value in _tensors(outputs)
                if value.numel() and not bool(torch.isfinite(value).all())
            ]
            if bad:
                raise _FirstBadModule(
                    {
                        "module": name,
                        "class": type(module).__name__,
                        "inputs": [
                            _stats(value) for value in list(_tensors(inputs))[:3]
                        ],
                        "outputs": [_stats(value) for value in bad[:3]],
                    }
                )

        return inspect

    try:
        for name, module in model.named_modules():
            handles.append(module.register_forward_hook(hook(name or "<model>")))
        with torch.autocast(device.type, dtype=dtype, enabled=True):
            compute()
    except _FirstBadModule as error:
        return error.details
    finally:
        for handle in handles:
            handle.remove()
    return None


def checked_training_forward(model, compute, *, device, amp_dtype, amp, batch=None):
    saved = _snapshot(model, device)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
        output, losses, loss = compute()
    bad = nonfinite_fields(output, loss)
    if not bad:
        return output, losses, loss, None
    details = {
        "stage": "training_forward",
        "amp_dtype": str(amp_dtype),
        "nonfinite_fields": bad,
        "sample_ids": list((batch or {}).get("pair_ids", [])),
        "input_stats": {
            key: _stats(batch[key])
            for key in ("protein_embeddings", "molecule_embeddings")
            if batch is not None and key in batch
        },
    }
    del output, losses, loss
    if not amp:
        _restore(model, saved, device)
        raise TrainingNumericalError(details)
    _restore(model, saved, device)
    details["first_nonfinite_module"] = _diagnose(model, compute, device, amp_dtype)
    _restore(model, saved, device)
    with torch.autocast(device.type, enabled=False):
        output, losses, loss = compute()
    retry_bad = nonfinite_fields(output, loss)
    if retry_bad:
        details.update(stage="training_fp32_retry", fp32_nonfinite_fields=retry_bad)
        _restore(model, saved, device)
        raise TrainingNumericalError(details)
    details["recovered_with"] = "float32"
    return output, losses, loss, details
