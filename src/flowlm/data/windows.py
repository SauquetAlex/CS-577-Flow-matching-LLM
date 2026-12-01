"""Training batches from a 1-D token stream (layout A).

Every sequence is ``[p prompt tokens][j finished canvases][noisy canvas]``,
a contiguous slice of the stream starting at a random offset. ``p`` (0..K-1)
and ``j`` are random but shared by the batch, so no padding is needed; the
batch size comes from a token budget. The flow target is ``E[noisy canvas]``.
"""

import torch


def sample_slices(
    stream: torch.Tensor,
    batch_size: int,
    length: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """``(batch_size, length)`` contiguous slices at random offsets (int64)."""
    starts = torch.randint(
        0, len(stream) - length + 1, (batch_size,), generator=generator
    )
    return torch.stack([stream[s : s + length] for s in starts.tolist()]).long()


def sample_batch(
    stream: torch.Tensor,
    k: int,
    window_len: int,
    tokens_per_batch: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """``(context (B, p + j*K), p, noisy-canvas tokens (B, K))``.

    The whole sequence (context + canvas) is at most ``window_len`` tokens.
    """
    p = int(torch.randint(0, k, (1,), generator=generator))
    max_j = (window_len - p) // k - 1  # finished canvases that fit
    if max_j < 0:
        raise ValueError("window too short for one canvas")
    j = int(torch.randint(0, max_j + 1, (1,), generator=generator))
    length = p + (j + 1) * k
    tokens = sample_slices(
        stream, max(1, tokens_per_batch // length), length, generator
    )
    return tokens[:, :-k], p, tokens[:, -k:]
