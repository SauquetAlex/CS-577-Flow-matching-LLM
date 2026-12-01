"""Training windows and canvases from a 1-D token stream.

A training example is a window of ``window_len`` consecutive tokens starting at a
random offset in the stream (any source; see ``flowlm.data.sources``). The first ``p``
tokens (random, ``0 <= p < K``) are the initial prompt, and canvases of ``K``
tokens tile the rest: canvas ``j`` covers ``[p + j*K, p + (j+1)*K)``. Every
window has the same number of canvases, ``(window_len - K + 1) // K``; leftover
tail tokens are only context. The flow target is ``X_1 = E[canvas tokens]``.
"""

import torch


def num_canvases(window_len: int, k: int) -> int:
    """Canvases per window; the same for every prompt offset ``p`` in ``[0, k)``."""
    return (window_len - k + 1) // k


def sample_windows(
    stream: torch.Tensor,
    batch_size: int,
    window_len: int,
    k: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows ``(B, window_len)`` and prompt offsets ``p`` ``(B,)``."""
    if num_canvases(window_len, k) < 1:
        raise ValueError("window too short for one canvas")
    starts = torch.randint(
        0, len(stream) - window_len + 1, (batch_size,), generator=generator
    )
    tokens = torch.stack([stream[s : s + window_len] for s in starts.tolist()]).long()
    p = torch.randint(0, k, (batch_size,), generator=generator)
    return tokens, p


def canvas_tokens(tokens: torch.Tensor, p: torch.Tensor, k: int) -> torch.Tensor:
    """The canvas tokens of each window, ``(B, n_canvases, k)``."""
    n = num_canvases(tokens.shape[1], k)
    idx = p.to(tokens.device)[:, None] + torch.arange(n * k, device=tokens.device)
    return tokens.gather(1, idx).view(-1, n, k)  # idx: (B, n*k)


def canvas_targets(
    embedding: torch.nn.Embedding, tokens: torch.Tensor, p: torch.Tensor, k: int
) -> torch.Tensor:
    """Flow targets ``X_1 = E[canvas tokens]``, ``(B, n_canvases, k, d)``."""
    with torch.no_grad():
        return embedding(canvas_tokens(tokens, p, k))
