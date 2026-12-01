"""Turn predicted embeddings back into tokens."""

import torch


def nearest_tokens(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Index of the row of ``table`` (V, d) closest in L2 to each vector of ``x``.

    Uses L2, not the largest dot product: a dot product favours large-norm rows.
    Pass only the real-token rows of E (E has untrained padding rows past the
    tokenizer's vocabulary).
    """
    x, table = x.float(), table.float()
    # ||x - e||^2 = ||x||^2 - 2 x.e + ||e||^2; ||x||^2 is the same for every e.
    scores = 2 * x @ table.T - table.pow(2).sum(-1)
    return scores.argmax(-1)
