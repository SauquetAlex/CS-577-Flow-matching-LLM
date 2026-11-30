"""Flow-time embedding e(t), added to every canvas row at the model input.

t in [0, 1] -> sinusoidal features (as in diffusion timestep embeddings) ->
Linear -> SiLU -> Linear -> e(t) in R^d. The last Linear is zero-initialized, so
e(t) = 0 at the start of training and the time signal is learned gradually.
"""

import math

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, hidden_size: int, num_freqs: int = 128, scale: float = 1000.0):
        """``hidden_size``: the model's d (from its config). ``scale`` maps t in
        [0, 1] to the [0, 1000] range the standard frequencies are designed for."""
        super().__init__()
        self.scale = scale
        # Geometric frequencies from 1 down to 1/10000.
        freqs = torch.exp(-math.log(10_000.0) * torch.arange(num_freqs) / num_freqs)
        self.freqs = nn.Buffer(freqs, persistent=False)
        self.fc1 = nn.Linear(2 * num_freqs, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """``t``: any shape, values in [0, 1]. Returns ``t.shape + (hidden_size,)``."""
        angles = (self.scale * t.float())[..., None] * self.freqs
        features = torch.cat([angles.cos(), angles.sin()], dim=-1)
        features = features.to(self.fc1.weight.dtype)
        return self.fc2(nn.functional.silu(self.fc1(features)))
