"""M1: held-out denoising of the flow model (the analogue of held-out MLM loss).

A fixed set of eval batches (OWT shard 79) is noised with fixed seeds at each t.
Per t we report the loss relative to predicting 0, the nearest-token accuracy of
the prediction, and the accuracy of decoding the noisy input itself (``X_t / t``);
the model is useful at t only if it beats that input baseline. Noise scale
changes what t means, so we also report accuracy at ``t*``, the t where the
input accuracy is 50% (found by bisection), to compare runs at equal information.
Computed here, not via ``training.metrics.evaluate_at_t``: that one has a fixed t
grid and no per-sequence values for confidence intervals.
"""

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from flowlm.data.windows import sample_batch
from flowlm.eval.canvas_acc import device_of
from flowlm.eval.stats import bootstrap_ci
from flowlm.models.decode import decode_vocab, nearest_tokens
from flowlm.models.flow_lm import FlowLM

M1_TS = (0.0, 0.25, 0.5, 0.75, 0.9)
Batch = tuple[torch.Tensor, int, torch.Tensor]  # context, prompt_len, canvas tokens


def eval_batches(
    stream: torch.Tensor,
    k: int,
    window_len: int = 128,
    tokens_per_batch: int = 4096,
    n_batches: int = 4,
    seed: int = 0,
) -> list[Batch]:
    """Fixed batches, each with its own prompt length and number of canvases."""
    g = torch.Generator().manual_seed(seed)
    return [
        sample_batch(stream, k, window_len, tokens_per_batch, g)
        for _ in range(n_batches)
    ]


def _nearest(x: torch.Tensor, table: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """``nearest_tokens`` over ``x`` ``(B, K, d)`` in chunks (big score matrix)."""
    flat = x.reshape(-1, x.shape[-1])
    out = torch.cat([nearest_tokens(c, table) for c in flat.split(chunk)])
    return out.reshape(x.shape[:-1])


def _noise(shape, noise_std: float, seed: int, like: torch.Tensor) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (noise_std * torch.randn(shape, generator=g)).to(like)


class Denoise:
    """The fixed noised batches; ``at(t)`` evaluates the model at one t."""

    def __init__(
        self,
        model: FlowLM,
        tokenizer: PreTrainedTokenizerBase,
        batches: list[Batch],
        seed: int = 0,
        seq_chunk: int = 32,
    ):
        self.model, self.tokenizer, self.seq_chunk = model, tokenizer, seq_chunk
        dev = device_of(model)
        self.table = model.embed.weight[: decode_vocab(tokenizer)]
        self.items = []
        for i, (ctx, p, canvas) in enumerate(batches):
            canvas = canvas.to(dev)
            x1 = model.embed(canvas)
            x0 = _noise(x1.shape, model.noise_std, seed + i, x1)
            self.items.append((ctx.to(dev), p, canvas, x1, x0))

    def input_acc(self, t: float) -> np.ndarray:
        """Per-sequence accuracy of decoding ``X_t / t``."""
        out = []
        for _, _, canvas, x1, x0 in self.items:
            x_t = t * x1 + (1 - t) * x0
            hit = _nearest(x_t / t, self.table) == canvas
            out.append(hit.float().mean(1).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def at(self, t: float) -> dict:
        mse, zero, acc, decoded = [], [], [], []
        for ctx, p, canvas, x1, x0 in self.items:
            x_t = t * x1 + (1 - t) * x0
            for s in range(0, canvas.shape[0], self.seq_chunk):
                sl = slice(s, s + self.seq_chunk)
                tt = torch.full((x_t[sl].shape[0],), t, device=x1.device)
                out = self.model.predict(ctx[sl], p, x_t[sl], tt.to(x1))
                pred, tok = out.x1_hat, self.model.decode(out, len(self.table))
                mse.append((pred - x1[sl]).float().pow(2).mean((1, 2)).cpu())
                zero.append(x1[sl].float().pow(2).mean((1, 2)).cpu())
                acc.append((tok == canvas[sl]).float().mean(1).cpu())
                decoded.append(tok.flatten().cpu())
        entry = {
            "t": t,
            "loss_ratio": bootstrap_ci(torch.cat(mse).numpy(), torch.cat(zero).numpy()),
            "acc": bootstrap_ci(torch.cat(acc).numpy()),
            "input_acc": bootstrap_ci(self.input_acc(t)) if t > 0 else None,
            "top_token": None,
            "top_share": None,
        }
        if t == 0:  # one-step generation from noise: collapse check
            flat = torch.cat(decoded)
            top = flat.mode().values
            entry["top_token"] = self.tokenizer.decode([int(top)])
            entry["top_share"] = float((flat == top).float().mean())
        return entry

    def equal_info_t(self, target: float = 0.5, lo=0.01, hi=0.99, iters=14):
        """t where the input accuracy crosses ``target``, or None if it never does."""
        if not self.input_acc(lo).mean() < target < self.input_acc(hi).mean():
            return None
        for _ in range(iters):
            mid = (lo + hi) / 2
            if self.input_acc(mid).mean() < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2


@torch.no_grad()
def evaluate_m1(
    model: FlowLM,
    tokenizer: PreTrainedTokenizerBase,
    stream: torch.Tensor,
    ts: tuple[float, ...] = M1_TS,
    seed: int = 0,
    **batch_kwargs,
) -> dict:
    """``{"per_t": [...], "equal_info": {"t", ...entry at t*} | None}``."""
    batches = eval_batches(stream, model.k, seed=seed, **batch_kwargs)
    d = Denoise(model, tokenizer, batches, seed)
    t_star = d.equal_info_t()
    return {
        "per_t": [d.at(t) for t in ts],
        "equal_info": None if t_star is None else d.at(t_star),
    }
