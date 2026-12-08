"""LM-head output: token logits W h from the pretrained head (W = E, frozen).

Logits are computed in float32, outside autocast (bf16 is too coarse for them),
and in chunks: one batch can hold thousands of canvas positions, each scored
against the whole vocabulary.
"""

import torch
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

CHUNK = 1024  # positions scored at once: ~1 GB of logits for 248k tokens


def _logits(h: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    with torch.autocast(h.device.type, enabled=False):
        return functional.linear(h.float(), table.float())


def _chunk_ce(h: torch.Tensor, table: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return functional.cross_entropy(_logits(h, table), y, reduction="sum")


def cross_entropy(
    hidden: torch.Tensor, table: torch.Tensor, tokens: torch.Tensor
) -> torch.Tensor:
    """Mean CE of ``tokens`` (...) under logits ``hidden @ table.T``.

    Chunks are checkpointed, so only one chunk of logits is alive at a time.
    """
    h, y = hidden.flatten(0, -2), tokens.flatten()
    losses = [
        checkpoint(_chunk_ce, hc, table, yc, use_reentrant=False)
        for hc, yc in zip(h.split(CHUNK), y.split(CHUNK), strict=True)
    ]
    return torch.stack(losses).sum() / y.numel()


def expected_embedding(hidden: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``softmax(W h) E``: the posterior-mean embedding X1_hat."""
    h = hidden.flatten(0, -2)
    with torch.autocast(h.device.type, enabled=False):
        out = [_logits(c, table).softmax(-1) @ table.float() for c in h.split(CHUNK)]
    return torch.cat(out).view(hidden.shape).to(table.dtype)


def argmax_tokens(hidden: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    h = hidden.flatten(0, -2)
    out = [_logits(c, table).argmax(-1) for c in h.split(CHUNK)]
    return torch.cat(out).view(hidden.shape[:-1])
