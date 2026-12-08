"""Flow-matching loss on one batch.

Sample a flow time t per sequence and noise X_0 ~ N(0, s^2 I) with
s = ``model.noise_std`` (a multiple of std(E)), build
``X_t = t X_1 + (1 - t) X_0`` with ``X_1 = E[canvas tokens]``, and regress the
model's prediction onto ``X_1``: ``|| X1_hat - X_1 ||^2``.
"""

import torch

from flowlm.models.flow_lm import FlowLM


def sample_t(
    n: int,
    dist: str,
    generator: torch.Generator,
    t_mean: float = 0.0,
    t_std: float = 1.0,
) -> torch.Tensor:
    if dist == "uniform":
        return torch.rand(n, generator=generator)
    if dist == "logit_normal":
        return (t_mean + t_std * torch.randn(n, generator=generator)).sigmoid()
    raise ValueError(f"unknown t_dist {dist!r}")


def flow_loss(
    model: FlowLM,
    context: torch.Tensor,
    prompt_len: int,
    canvas: torch.Tensor,
    t_dist: str,
    generator: torch.Generator,
    t_mean: float = 0.0,
    t_std: float = 1.0,
) -> torch.Tensor:
    x1 = model.embed(canvas)  # frozen E: no gradient
    t = sample_t(x1.shape[0], t_dist, generator, t_mean, t_std).to(x1)
    x0 = model.noise_std * torch.randn(x1.shape, generator=generator).to(x1)
    tt = t[:, None, None]
    x_t = tt * x1 + (1 - tt) * x0
    return (model(context, prompt_len, x_t, t) - x1).float().pow(2).mean()
