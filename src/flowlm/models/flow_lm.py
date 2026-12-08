"""The flow model: pretrained Qwen3.5 + time embedding + linear output head.

Layout ("A"): one sequence per example,

    [ prompt (p tokens) ][ finished canvases (clean text) ][ noisy canvas (K) ]

The prompt and finished canvases enter through the frozen token embedding E.
The noisy canvas enters as ``X_t + e(t)``. The head maps the final hidden states
at the K canvas positions to the prediction ``X1_hat`` of ``E[canvas tokens]``.

Attention uses ``canvas_mask``; with ``deltanet_backward`` the DeltaNet layers
also read the noisy canvas right to left (``BackwardDeltaNet``). For generation,
``prefill`` reads finished text into a cache and ``denoise`` predicts a noisy
canvas on top of it.
"""

import copy

import torch
from torch import nn
from transformers import DynamicCache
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
        input_rescale: bool = True,
    ):
        """``head_init_std``: the head starts random but near 0. Final hidden
        states have RMS ~4, so outputs start at ~128 * std (~0.013 for 1e-4),
        below the scale of E's entries (~0.02). ``input_rescale=False`` feeds the
        noisy canvas to layer 0 unscaled (ablation of ``scale_input``)."""
        super().__init__()
        self.base = base
        self.k = k
        self.input_rescale = input_rescale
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
        """Predict ``X1_hat`` for the noisy canvas (training; no cache).

        context: ``(B, S)`` token ids, the prompt then finished canvases
            (``S - prompt_len`` must be a multiple of K).
        prompt_len: length of the prompt part, shared by the batch.
        x_t: ``(B, K, d)`` noisy canvas.  t: ``(B,)`` flow time.
        Returns ``(B, K, d)``.
        """
        inputs = torch.cat([self.embed(context), self.canvas_input(x_t, t)], dim=1)
        hidden = self._run(inputs, prompt_len, cache=None, noisy_canvas=True)
        return self.head(hidden[:, -self.k :])

    def prefill(
        self, tokens: torch.Tensor, prompt_len: int, cache: DynamicCache
    ) -> None:
        """Read finished text (prompt and/or canvases) into ``cache``, in place."""
        self._run(self.embed(tokens), prompt_len, cache, noisy_canvas=False)

    def denoise(
        self, cache: DynamicCache, prompt_len: int, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """``forward`` for a noisy canvas on top of a cached context.

        Runs on a copy of ``cache``: the DeltaNet state cannot be rolled back, and
        every Euler step must see the same context.
        """
        hidden = self._run(
            self.canvas_input(x_t, t),
            prompt_len,
            copy.deepcopy(cache),
            noisy_canvas=True,
        )
        return self.head(hidden)

    def canvas_input(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """What layer 0 reads at the noisy canvas: rescaled X_t plus e(t)."""
        if self.input_rescale:
            x_t = self.scale_input(x_t, t)
        return x_t + self.time_embed(t)[:, None, :]

    def _run(
        self,
        inputs: torch.Tensor,
        prompt_len: int,
        cache: DynamicCache | None,
        noisy_canvas: bool,
    ) -> torch.Tensor:
        """Final hidden states for ``inputs`` (B, Q, d), after the cached positions.

        The attention mask is the rows of ``canvas_mask`` for the new positions.
        With ``noisy_canvas`` the last K inputs are the noisy canvas, which the
        optional backward DeltaNet read also covers.

        Under gradient checkpointing, ``backward()`` recomputes layer forwards
        after this returns, so ``active`` stays set until the next call.
        """
        past = cache.get_seq_length() if cache is not None else 0
        total = past + inputs.shape[1]
        mask = canvas_mask(prompt_len, total, self.k, self.bidirectional, inputs.device)
        backward = [m for m in self.base.modules() if isinstance(m, BackwardDeltaNet)]
        for m in backward:
            m.active = noisy_canvas
        try:
            return self.base.model(
                inputs_embeds=inputs,
                # Custom mask for the attention layers; DeltaNet layers need none.
                attention_mask={
                    "full_attention": mask[None, None, past:],
                    "linear_attention": None,
                },
                past_key_values=cache,
                use_cache=cache is not None,
            ).last_hidden_state
        finally:
            if not self._recompute_later():
                for m in backward:
                    m.active = False

    def _recompute_later(self) -> bool:
        return (
            self.training
            and torch.is_grad_enabled()
            and self.base.is_gradient_checkpointing
        )

    def enable_grad_ckpt(self) -> None:
        """Recompute each decoder layer's activations in backward (less memory)."""
        self.base.gradient_checkpointing_enable({"use_reentrant": False})
