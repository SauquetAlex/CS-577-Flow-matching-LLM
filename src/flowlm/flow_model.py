"""The flow model: pretrained Qwen3.5 + time embedding + linear output head.

Layout ("A"): one sequence per example,

    [ prompt (p tokens) ][ finished canvases (clean text) ][ noisy canvas (K) ]

The prompt and finished canvases enter through the frozen token embedding E.
The noisy canvas enters as ``X_t + e(t)``. The head maps the final hidden states
at the K canvas positions to the prediction ``X1_hat`` of ``E[canvas tokens]``.

Attention mask (full-attention layers): causal over the prompt; each canvas sees
everything before it plus its own K x K block (bidirectional if enabled, else
causal). DeltaNet layers are unchanged: they read left to right.
"""

import torch
from torch import nn
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

from flowlm.time_embedding import TimeEmbedding


def canvas_mask(
    prompt_len: int, seq_len: int, k: int, bidirectional: bool, device=None
) -> torch.Tensor:
    """Boolean ``(seq_len, seq_len)`` mask, True = may attend.

    Canvases tile positions ``prompt_len, prompt_len + k, ...``; with
    ``bidirectional`` each canvas also sees its own later positions.
    """
    if (seq_len - prompt_len) % k:
        raise ValueError("positions after the prompt must be whole canvases")
    pos = torch.arange(seq_len, device=device)
    mask = pos[None, :] <= pos[:, None]  # causal
    if bidirectional:
        block = torch.where(pos >= prompt_len, (pos - prompt_len) // k, -1)
        same_canvas = (block[:, None] == block[None, :]) & (block[:, None] >= 0)
        mask |= same_canvas
    return mask


class FlowLM(nn.Module):
    def __init__(
        self,
        base: Qwen3_5ForCausalLM,
        k: int,
        bidirectional: bool,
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
        # E is both the input table and the flow target, so it stays fixed.
        # (The LM head is the same tensor, so it is frozen too; we don't use it.)
        param.requires_grad_(False)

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
        canvas_in = x_t + self.time_embed(t)[:, None, :]
        inputs = torch.cat([self.embed(context), canvas_in], dim=1)
        mask = canvas_mask(
            prompt_len, inputs.shape[1], self.k, self.bidirectional, inputs.device
        )
        hidden = self.base.model(
            inputs_embeds=inputs,
            # Custom mask for the attention layers; DeltaNet layers need none.
            attention_mask={
                "full_attention": mask[None, None],
                "linear_attention": None,
            },
            use_cache=False,
        ).last_hidden_state
        return self.head(hidden[:, -self.k :])
