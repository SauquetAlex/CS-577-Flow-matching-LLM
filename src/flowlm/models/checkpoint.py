"""Rebuild a trained FlowLM from a checkpoint written by flowlm.training.train."""

from pathlib import Path

import torch

from flowlm.models.base import load_text_model
from flowlm.models.flow_lm import FlowLM

# Not stored in trainable-only ``step_{n}.pt`` files: the frozen E and its tied head.
FROZEN_KEYS = {"base.model.embed_tokens.weight", "base.lm_head.weight"}


def load_checkpoint(path: str | Path, device: str | torch.device | None = None):
    """``(model, tokenizer, config)`` from a run dir, ``model.pt`` or ``step_{n}.pt``.

    A run dir means its ``model.pt``. Step files hold trainable parameters only;
    E comes from the pretrained base model.
    """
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
        input_rescale=not cfg.get("no_input_rescale", False),
        output=cfg.get("output", "linear"),
        vocab_size=len(tok),
        self_cond=cfg.get("self_cond", False),
    )
    result = model.load_state_dict(ckpt["model"], strict=False)
    missing = set(result.missing_keys) - FROZEN_KEYS
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"{path}: missing {sorted(missing)}, unexpected {result.unexpected_keys}"
        )
    return model.eval(), tok, cfg
