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
) -> dict:
    """Metrics at each t in ``EVAL_TS``: ``{"per_t": [{"t", "loss_ratio", "acc",
    "input_acc", "top_token", "top_share"}, ...]}``, plus "acc_sc"
    (accuracy of a second pass that reads the first pass's guess) with
    self-conditioning.

    ``input_acc`` is None at t = 0; ``top_token``/``top_share`` are None at t > 0.
    """
    e = model.embed.weight
    table = e[: len(tokenizer)]  # real tokens (E has padding rows past them)
    x1 = model.embed(canvas)
    zero_loss = x1.float().pow(2).mean()
    noise = torch.randn(x1.shape, generator=torch.Generator().manual_seed(seed))
    x0 = model.noise_std * noise.to(x1)
    per_t = []
    for t in EVAL_TS:
        x_t = t * x1 + (1 - t) * x0
        tt = torch.full((canvas.shape[0],), t, device=e.device, dtype=e.dtype)
        out = model.predict(context, prompt_len, x_t, tt)
        pred, decoded = out.x1_hat, model.decode(out, len(tokenizer))
        row = {
            "t": t,
            "loss_ratio": ((pred - x1).float().pow(2).mean() / zero_loss).item(),
            "acc": (decoded == canvas).float().mean().item(),
            "input_acc": None,
            "top_token": None,
            "top_share": None,
        }
        if model.self_cond is not None:
            again = model.predict(context, prompt_len, x_t, tt, pred)
            hit = model.decode(again, len(tokenizer)) == canvas
            row["acc_sc"] = hit.float().mean().item()
        if t > 0:
            base = nearest_tokens(x_t / t, table) == canvas
            row["input_acc"] = base.float().mean().item()
        else:
            flat = decoded.flatten().cpu()  # small; torch.mode isn't on every device
            top = flat.mode().values
            row["top_token"] = tokenizer.decode(top)
            row["top_share"] = (flat == top).float().mean().item()
        per_t.append(row)
    return {"per_t": per_t}


def format_eval(d: dict) -> str:
    """The one-line stdout summary of ``evaluate_at_t``'s result."""
    parts = []
    for r in d["per_t"]:
        part = f"t={r['t']}: loss x{r['loss_ratio']:.2f} acc {r['acc']:.1%}"
        if "acc_sc" in r:
            part += f" sc {r['acc_sc']:.1%}"
        if r["input_acc"] is not None:
            part += f" (input {r['input_acc']:.1%})"
        else:
            part += f" top token {r['top_token']!r} ({r['top_share']:.0%})"
        parts.append(part)
    return " | ".join(parts)
