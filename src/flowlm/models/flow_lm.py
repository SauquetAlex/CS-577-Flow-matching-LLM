"""The flow model: pretrained Qwen3.5 + time embedding + linear output head.

Layout ("A"): one sequence per example,

    [ prompt (p tokens) ][ finished canvases (clean text) ][ noisy canvas (K) ]

The prompt and finished canvases enter through the frozen token embedding E.
The noisy canvas enters as ``X_t + e(t)``. The head maps the final hidden states
at the K canvas positions to the prediction ``X1_hat`` of ``E[canvas tokens]``.

Attention uses ``canvas_mask``; with ``deltanet_backward`` the DeltaNet layers
also read the noisy canvas right to left (``BackwardDeltaNet``).
"""

import torch
from torch import nn
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from flowlm.models.backward_deltanet import BackwardDeltaNet
from flowlm.models.canvas_mask import canvas_mask
from flowlm.models.time_embedding import TimeEmbedding


class FlowLM(nn.Module):
    def __init__(
        self,
        base: Qwen3_5ForCausalLM,
        k: int,
        bidirectional: bool,
        deltanet_backward: bool = False,
        noise_scale: float = 8.0,
        head_init_std: float = 1e-4,
    ):
        """``head_init_std``: the head starts random but near 0. Final hidden
        states have RMS ~4, so outputs start at ~128 * std (~0.013 for 1e-4),
        below the scale of E's entries (~0.02)."""
        super().__init__()
        self.base = base
        self.k = k
        self.bidirectional = bidirectional
        d = base.config.hidden_size
        param = base.model.embed_tokens.weight
        self.time_embed = TimeEmbedding(d).to(param.device, param.dtype)
        self.head = nn.Linear(d, d).to(param.device, param.dtype)
        nn.init.normal_(self.head.weight, std=head_init_std)
        nn.init.zeros_(self.head.bias)
        if deltanet_backward:
            for layer in base.model.layers:
                deltanet = getattr(layer, "linear_attn", None)
                if isinstance(deltanet, Qwen3_5GatedDeltaNet):
                    layer.linear_attn = BackwardDeltaNet(deltanet, k)
        # E is both the input table and the flow target, so it stays fixed.
        # (The LM head is the same tensor, so it is frozen too; we don't use it.)
        param.requires_grad_(False)
        # Flow noise X_0 ~ N(0, noise_std^2 I), noise_std = noise_scale * std(E).
        # The default 8 makes the noisy canvas reveal its tokens (nearest
        # embedding) about half the time at t = 0.5, as measured by
        # flowlm.tools.calibrate_noise on 0.8B; rerun it for other models.
        self.embed_std = param.detach().float().std().item()
        self.noise_std = noise_scale * self.embed_std

    def scale_input(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Rescale the noisy canvas to the size of a token embedding (EDM's c_in).

        X_t = t E[y] + (1 - t) X_0 has per-entry std sqrt(t^2 s_E^2 + (1-t)^2
        s_n^2), up to ~8x an embedding's at t = 0. Layer 0 only ever saw
        embeddings, so it reads X_t scaled to std s_E at every t. The flow and
        the target are unchanged; this only normalizes what the network reads.
        """
        tt = t.float()[:, None, None]
        std = (tt**2 * self.embed_std**2 + (1 - tt) ** 2 * self.noise_std**2).sqrt()
        return x_t * (self.embed_std / std).to(x_t.dtype)

    @property
    def embed(self) -> nn.Embedding:
        return self.base.model.embed_tokens

    def forward(
        self,
        context: torch.Tensor,
        prompt_len: int,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ``X1_hat`` for the noisy canvas.

        context: ``(B, S)`` token ids, the prompt then finished canvases
            (``S - prompt_len`` must be a multiple of K).
        prompt_len: length of the prompt part, shared by the batch.
        x_t: ``(B, K, d)`` noisy canvas.  t: ``(B,)`` flow time.
        Returns ``(B, K, d)``.
        """
        canvas_in = self.scale_input(x_t, t) + self.time_embed(t)[:, None, :]
        inputs = torch.cat([self.embed(context), canvas_in], dim=1)
        mask = canvas_mask(
            prompt_len, inputs.shape[1], self.k, self.bidirectional, inputs.device
        )
        backward = [m for m in self.base.modules() if isinstance(m, BackwardDeltaNet)]
        for m in backward:
            m.active = True  # the last K positions are the noisy canvas
        try:
            hidden = self.base.model(
                inputs_embeds=inputs,
                # Custom mask for the attention layers; DeltaNet layers need none.
                attention_mask={
                    "full_attention": mask[None, None],
                    "linear_attention": None,
                },
                use_cache=False,
            ).last_hidden_state
        finally:
            for m in backward:
                m.active = False
        return self.head(hidden[:, -self.k :])
