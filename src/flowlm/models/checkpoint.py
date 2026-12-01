"""Rebuild a trained FlowLM from a checkpoint written by flowlm.training.train."""

from pathlib import Path

import torch

from flowlm.models.base import load_text_model
from flowlm.models.flow_lm import FlowLM


def load_checkpoint(path: str | Path, device: str | torch.device | None = None):
    """``(model, tokenizer, config)`` from ``<run dir>/model.pt`` or the file."""
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    base, tok = load_text_model(cfg["model"], device, getattr(torch, cfg["dtype"]))
    model = FlowLM(
        base,
        cfg["k"],
        cfg["bidirectional"],
        cfg["deltanet_backward"],
        cfg["noise_scale"],
    )
    model.load_state_dict(ckpt["model"])
    return model.eval(), tok, cfg
