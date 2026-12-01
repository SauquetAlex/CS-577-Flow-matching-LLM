"""Generate text canvas by canvas.

A prompt of P tokens is laid out as in training: the first ``P mod K`` tokens
are the causal prompt and the rest are finished canvases. Each new canvas
starts from noise X_0 ~ N(0, noise_std^2 I) and takes N Euler steps of the
flow, t_n = n / N:

    X1_hat = model(context, X_t, t_n)
    X_t   <- X_t + (1 / N) * (X1_hat - X_t) / (1 - t_n)

The last step lands exactly on X1_hat, which is decoded to the nearest real
token embedding and appended to the context as finished text.
"""

import torch
from transformers import DynamicCache

from flowlm.models.decode import nearest_tokens
from flowlm.models.flow_lm import FlowLM


def euler_step(
    x_t: torch.Tensor, x1_hat: torch.Tensor, n: int, n_steps: int
) -> torch.Tensor:
    t = n / n_steps
    return x_t + (1 / n_steps) * (x1_hat - x_t) / (1 - t)


@torch.no_grad()
def generate(
    model: FlowLM,
    prompt: torch.Tensor,
    n_canvases: int,
    n_steps: int,
    vocab_size: int,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """``(B, n_canvases * K)`` new token ids after ``prompt`` ``(B, P)``.

    ``vocab_size``: decode only to the first ``vocab_size`` rows of E (the real
    tokens; E has padding rows). ``use_cache=False`` recomputes the whole
    context at every step (slow; reference for testing).
    """
    k, e = model.k, model.embed.weight
    b, p_total = prompt.shape
    prompt_len = p_total % k
    context = prompt
    cache = DynamicCache(config=model.base.config) if use_cache else None
    if cache is not None and p_total > 0:
        model.prefill(prompt, prompt_len, cache)
    out = []
    for _ in range(n_canvases):
        noise = torch.randn((b, k, e.shape[1]), generator=generator)
        x = model.noise_std * noise.to(e)
        for n in range(n_steps):
            t = torch.full((b,), n / n_steps, device=e.device, dtype=e.dtype)
            if cache is not None:
                x1_hat = model.denoise(cache, prompt_len, x, t)
            else:
                x1_hat = model(context, prompt_len, x, t)
            x = euler_step(x, x1_hat, n, n_steps)
        tokens = nearest_tokens(x, e[:vocab_size])
        out.append(tokens)
        context = torch.cat([context, tokens], dim=1)
        if cache is not None:
            model.prefill(tokens, prompt_len, cache)
    return torch.cat(out, dim=1)
