"""The canvas attention mask for the full-attention layers.

Causal over the prompt; after it, canvases of K tokens. Each canvas sees
everything before it plus its own K x K block: all of it if bidirectional,
otherwise only its earlier positions (plain causal).
"""

import torch


def canvas_mask(
    prompt_len: int, seq_len: int, k: int, bidirectional: bool, device=None
) -> torch.Tensor:
    """Boolean ``(seq_len, seq_len)`` mask, True = may attend.

    Canvases tile positions ``prompt_len, prompt_len + k, ...``; with
    ``bidirectional`` each canvas also sees its own later positions.
    """
    if (seq_len - prompt_len) % k:
        raise ValueError("positions after the prompt must be whole canvases")
    pos = torch.arange(seq_len, device=device)
    mask = pos[None, :] <= pos[:, None]  # causal
    if bidirectional:
        block = torch.where(pos >= prompt_len, (pos - prompt_len) // k, -1)
        same_canvas = (block[:, None] == block[None, :]) & (block[:, None] >= 0)
        mask |= same_canvas
    return mask
