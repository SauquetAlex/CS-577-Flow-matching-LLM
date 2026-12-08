"""The flow model: pretrained Qwen3.5 + time embedding + linear output head.

Layout ("A"): one sequence per example,

    [ prompt (p tokens) ][ finished canvases (clean text) ][ noisy canvas (K) ]

The prompt and finished canvases enter through the frozen token embedding E.
The noisy canvas enters as ``X_t + e(t)``. The head maps the final hidden states
at the K canvas positions to the prediction ``X1_hat`` of ``E[canvas tokens]``:
a new linear head (``output="linear"``, trained with MSE), or the pretrained LM
head (``output="lm_head"``, trained with CE; ``X1_hat = softmax(W h) E``).

Attention uses ``canvas_mask``; with ``deltanet_backward`` the DeltaNet layers
also read the noisy canvas right to left (``BackwardDeltaNet``). For generation,
``prefill`` reads finished text into a cache and ``denoise`` predicts a noisy
canvas on top of it.
"""

import copy
from typing import NamedTuple

import torch
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from flowlm.models.backward_deltanet import BackwardDeltaNet
from flowlm.models.canvas_mask import canvas_mask
from flowlm.models.decode import nearest_tokens
from flowlm.models.lm_head import argmax_tokens, expected_embedding
from flowlm.models.time_embedding import TimeEmbedding


class Prediction(NamedTuple):
    x1_hat: torch.Tensor  # (B, K, d), in embedding space
    hidden: torch.Tensor  # (B, K, d), final hidden states of the canvas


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
        output: str = "linear",
        vocab_size: int | None = None,
        self_cond: bool = False,
    ):
        """``head_init_std``: the head starts random but near 0. Final hidden
        states have RMS ~4, so outputs start at ~128 * std (~0.013 for 1e-4),
        below the scale of E's entries (~0.02). ``input_rescale=False`` feeds the
        noisy canvas to layer 0 unscaled (ablation of ``scale_input``).
        ``vocab_size`` (lm_head only): number of real tokens, ``len(tokenizer)``;
        E has untrained padding rows past them.
        ``self_cond``: the canvas input also gets a linear map, zero at the start,
        of the previous guess ``X1_hat`` (Analog Bits self-conditioning)."""
        super().__init__()
        if output not in ("linear", "lm_head"):
            raise ValueError(f"unknown output {output!r}")
        if output == "lm_head" and vocab_size is None:
            raise ValueError("output='lm_head' needs vocab_size")
        self.output = output
        self.vocab_size = vocab_size
        self.base = base
        self.k = k
        self.input_rescale = input_rescale
        self.bidirectional = bidirectional
        d = base.config.hidden_size
        param = base.model.embed_tokens.weight
        self.time_embed = TimeEmbedding(d).to(param.device, param.dtype)
        if output == "linear":
            self.head = nn.Linear(d, d).to(param.device, param.dtype)
            nn.init.normal_(self.head.weight, std=head_init_std)
            nn.init.zeros_(self.head.bias)
        self.self_cond = None
        if self_cond:
            self.self_cond = nn.Linear(d, d, bias=False).to(param.device, param.dtype)
            nn.init.zeros_(self.self_cond.weight)
        if deltanet_backward:
            for layer in base.model.layers:
                deltanet = getattr(layer, "linear_attn", None)
                if isinstance(deltanet, Qwen3_5GatedDeltaNet):
                    layer.linear_attn = BackwardDeltaNet(deltanet, k)
        # E is both the input table and the flow target, so it stays fixed.
        # (The LM head is the same tensor, so it is frozen too.)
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
        """Predict ``X1_hat`` for the noisy canvas (no cache).

        context: ``(B, S)`` token ids, the prompt then finished canvases
            (``S - prompt_len`` must be a multiple of K).
        prompt_len: length of the prompt part, shared by the batch.
        x_t: ``(B, K, d)`` noisy canvas.  t: ``(B,)`` flow time.
        Returns ``(B, K, d)``.
        """
        return self.predict(context, prompt_len, x_t, t).x1_hat

    def predict(
        self,
        context: torch.Tensor,
        prompt_len: int,
        x_t: torch.Tensor,
        t: torch.Tensor,
        guess: torch.Tensor | None = None,
    ) -> Prediction:
        """``guess``: previous ``X1_hat`` for self-conditioning, if there is one."""
        return self._predict(self.canvas_hidden(context, prompt_len, x_t, t, guess))

    def canvas_hidden(
        self,
        context: torch.Tensor,
        prompt_len: int,
        x_t: torch.Tensor,
        t: torch.Tensor,
        guess: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Final hidden states ``(B, K, d)`` at the noisy canvas."""
        canvas = self.canvas_input(x_t, t, guess)
        inputs = torch.cat([self.embed(context), canvas], dim=1)
        hidden = self._run(inputs, prompt_len, cache=None, noisy_canvas=True)
        return hidden[:, -self.k :]

    @property
    def token_table(self) -> torch.Tensor:
        """Rows of E for the real tokens, shared by the logits and ``X1_hat``."""
        return self.embed.weight[: self.vocab_size]

    def _predict(self, hidden: torch.Tensor) -> Prediction:
        if self.output == "lm_head":
            return Prediction(expected_embedding(hidden, self.token_table), hidden)
        return Prediction(self.head(hidden), hidden)

    def decode(self, pred: Prediction, vocab_size: int) -> torch.Tensor:
        """Token ids ``(B, K)``: argmax logits (lm_head, all real tokens), or the
        nearest of the first ``vocab_size`` embeddings (linear)."""
        if self.output == "lm_head":
            return argmax_tokens(pred.hidden, self.token_table)
        return nearest_tokens(pred.x1_hat, self.embed.weight[:vocab_size])

    def prefill(
        self, tokens: torch.Tensor, prompt_len: int, cache: DynamicCache
    ) -> None:
        """Read finished text (prompt and/or canvases) into ``cache``, in place."""
        self._run(self.embed(tokens), prompt_len, cache, noisy_canvas=False)

    def denoise(
        self,
        cache: DynamicCache,
        prompt_len: int,
        x_t: torch.Tensor,
        t: torch.Tensor,
        guess: torch.Tensor | None = None,
    ) -> Prediction:
        """``predict`` for a noisy canvas on top of a cached context.

        Runs on a copy of ``cache``: the DeltaNet state cannot be rolled back, and
        every Euler step must see the same context.
        """
        hidden = self._run(
            self.canvas_input(x_t, t, guess),
            prompt_len,
            copy.deepcopy(cache),
            noisy_canvas=True,
        )
        return self._predict(hidden)

    def canvas_input(
        self, x_t: torch.Tensor, t: torch.Tensor, guess: torch.Tensor | None = None
    ) -> torch.Tensor:
        """What layer 0 reads at the noisy canvas: rescaled X_t plus e(t), plus the
        mapped previous guess with self-conditioning."""
        if self.input_rescale:
            x_t = self.scale_input(x_t, t)
        x = x_t + self.time_embed(t)[:, None, :]
        if self.self_cond is not None and guess is not None:
            x = x + self.self_cond(guess.to(self.self_cond.weight.dtype))
        return x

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
