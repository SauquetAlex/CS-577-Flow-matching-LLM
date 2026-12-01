"""Progress diagnostics logged during training, at fixed flow times t.

For each t: the loss relative to always predicting 0, the token accuracy of the
model's prediction (nearest real-token embedding), and the accuracy of the
trivial baseline that decodes the noisy input itself (``X_t / t``). The model is
useful at t only if it beats that baseline. At t = 0 the prediction is one-step
generation from pure noise; we also report its most common decoded token, to
catch collapse onto one "average" token.
"""

import torch
from transformers import PreTrainedTokenizerBase

from flowlm.models.decode import nearest_tokens
from flowlm.models.flow_lm import FlowLM

EVAL_TS = (0.0, 0.25, 0.5, 0.75, 0.9)


@torch.no_grad()
def evaluate_at_t(
    model: FlowLM,
    context: torch.Tensor,
    prompt_len: int,
    canvas: torch.Tensor,
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 0,
) -> str:
    """One log line summarizing the model at each t in ``EVAL_TS``."""
    e = model.embed.weight
    table = e[: len(tokenizer)]  # real tokens (E has padding rows past them)
    x1 = model.embed(canvas)
    zero_loss = x1.float().pow(2).mean()
    noise = torch.randn(x1.shape, generator=torch.Generator().manual_seed(seed))
    x0 = model.noise_std * noise.to(x1)
    parts = []
    for t in EVAL_TS:
        x_t = t * x1 + (1 - t) * x0
        tt = torch.full((canvas.shape[0],), t, device=e.device, dtype=e.dtype)
        pred = model(context, prompt_len, x_t, tt)
        ratio = (pred - x1).float().pow(2).mean() / zero_loss
        decoded = nearest_tokens(pred, table)
        acc = (decoded == canvas).float().mean()
        part = f"t={t}: loss x{ratio:.2f} acc {acc:.1%}"
        if t > 0:
            base = (nearest_tokens(x_t / t, table) == canvas).float().mean()
            part += f" (input {base:.1%})"
        else:
            flat = decoded.flatten().cpu()  # small; torch.mode isn't on every device
            top = flat.mode().values
            share = (flat == top).float().mean()
            part += f" top token {tokenizer.decode(top)!r} ({share:.0%})"
        parts.append(part)
    return " | ".join(parts)
