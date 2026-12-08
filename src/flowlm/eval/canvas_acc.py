"""M2: next-canvas accuracy.

Given a held-out prefix, predict the next ``T`` (16) tokens and count exact
matches with the true continuation, overall and per position. The flow model
starts from noise (``N`` Euler steps, fixed noise seed). Base Qwen samples
ancestrally at T = 1 (like for like) and greedily (mode-seeking reference),
through ``model.generate`` on token ids so positions stay aligned.
"""

import math

import numpy as np
import torch
from torch import nn

from flowlm.eval.prompts import PromptSet, group_by_length
from flowlm.eval.stats import bootstrap_ci
from flowlm.generation.generate import generate
from flowlm.models.flow_lm import FlowLM

M2_STEPS = (1, 4, 16)


def device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def flow_continue(
    model: FlowLM,
    ids: torch.Tensor,
    n_new: int,
    n_steps: int,
    vocab_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """``(B, n_new)`` tokens after ``ids`` ``(B, P)``: whole canvases, truncated."""
    out = generate(
        model,
        ids.to(device_of(model)),
        math.ceil(n_new / model.k),
        n_steps,
        vocab_size,
        generator,
    )
    return out[:, :n_new].cpu()


@torch.no_grad()
def ar_continue(
    model, ids: torch.Tensor, n_new: int, sample: bool, pad_id: int = 0
) -> torch.Tensor:
    """``(B, n_new)`` tokens after ``ids`` from a causal LM.

    ``sample``: ancestral sampling at T = 1 (no top-k/top-p); else greedy. EOS is
    blocked so every row has exactly ``n_new`` tokens.
    """
    ids = ids.to(device_of(model))
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=n_new,
        min_new_tokens=n_new,
        pad_token_id=pad_id,
        **(
            {"do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": 1.0}
            if sample
            else {"do_sample": False}
        ),
    )
    return out[:, ids.shape[1] :].cpu()


def canvas_hits(
    model,
    prompts: PromptSet,
    mode: str | int,
    vocab_size: int,
    seed: int = 0,
    batch_size: int = 64,
) -> np.ndarray:
    """``(n, T)`` bool: continuation token matches the truth.

    ``mode``: an int ``N`` (flow, N Euler steps), ``"ancestral"`` or ``"greedy"``.
    """
    n_new = prompts.targets.shape[1]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    hits = torch.zeros(prompts.targets.shape, dtype=torch.bool)
    for idx, batch in group_by_length(prompts.prefixes, batch_size):
        if isinstance(mode, int):
            pred = flow_continue(model, batch, n_new, mode, vocab_size, gen)
        else:
            pred = ar_continue(model, batch, n_new, sample=mode == "ancestral")
        hits[idx] = pred == prompts.targets[idx]
    return hits.numpy()


def summarize(hits: np.ndarray) -> dict:
    """Mean and per-position accuracy, each with a bootstrap CI over prompts."""
    return {
        "acc": bootstrap_ci(hits.mean(1)),
        "per_position": bootstrap_ci(hits.astype(np.float64)),
    }


def evaluate_m2(
    model,
    prompts: PromptSet,
    vocab_size: int,
    steps: tuple[int, ...] = M2_STEPS,
    seed: int = 0,
    batch_size: int = 64,
) -> dict:
    """Keys ``N<steps>`` for a FlowLM, ``ancestral`` and ``greedy`` for a causal LM."""
    modes = (
        {f"N{n}": n for n in steps}
        if isinstance(model, FlowLM)
        else {"ancestral": "ancestral", "greedy": "greedy"}
    )
    return {
        name: summarize(canvas_hits(model, prompts, mode, vocab_size, seed, batch_size))
        for name, mode in modes.items()
    }
