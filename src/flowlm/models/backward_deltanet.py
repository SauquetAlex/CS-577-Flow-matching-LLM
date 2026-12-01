"""Optional backward read for DeltaNet layers (the bidirectional-DeltaNet ablation).

DeltaNet reads strictly left to right, so the attention mask cannot make it
bidirectional. This wrapper adds a right-to-left read over the noisy canvas.
"""

import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet


class BackwardDeltaNet(nn.Module):
    """A DeltaNet layer that also reads the noisy canvas right to left.

    Forward: the original layer over the whole sequence, unchanged. Backward
    (only while ``active``): the same layer (same weights) over the last K
    positions, i.e. the noisy canvas, reversed and from an empty state, so it
    only sees that canvas. Output there is ``forward + gate * backward``;
    ``gate`` starts at 0, so at init the layer is exactly the pretrained one.
    Finished canvases are read forward only, in training and in generation.
    """

    def __init__(self, deltanet: Qwen3_5GatedDeltaNet, k: int):
        super().__init__()
        self.deltanet = deltanet
        self.k = k
        w = deltanet.out_proj.weight
        self.gate = nn.Parameter(
            torch.zeros(deltanet.hidden_size, device=w.device, dtype=w.dtype)
        )
        self.active = False

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        out = self.deltanet(hidden_states, **kwargs)
        if not self.active:
            return out
        canvas = hidden_states[:, -self.k :].flip(1)
        # chunk_size=K: the canvas is one chunk of HF's reference delta rule
        # (its default pads every sequence to 64, 4x the memory for K=16).
        back = self.deltanet(canvas, chunk_size=self.k).flip(1)
        return torch.cat(
            [out[:, : -self.k], out[:, -self.k :] + self.gate * back], dim=1
        )
