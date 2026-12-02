"""M3: generative perplexity of sampled continuations, plus diversity checks.

Each model continues 64-token OWT prompts by 128 tokens (flow: ``N`` Euler steps
per canvas; base Qwen: ancestral sampling at T = 1, and greedy). The samples are
scored by a judge LM (GPT-2 Large, never Qwen) conditioned on the prompt, as a
token-weighted perplexity. Low PPL alone rewards repetition, so we also report
unigram entropy, distinct-2/3 and top-token share (on Qwen token ids), and
tokens/s. The true continuations get the same treatment as the human reference.

Generation and scoring are separate steps so the generator can be freed before
the judge is loaded.
"""

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from flowlm.device import resolve_device
from flowlm.eval.canvas_acc import ar_continue, device_of, flow_continue
from flowlm.eval.prompts import PromptSet, group_by_length
from flowlm.eval.stats import bootstrap_ci, exp_ci
from flowlm.models.base import load_tokenizer
from flowlm.models.flow_lm import FlowLM

M3_STEPS = (4, 16)
JUDGE_NAME = "openai-community/gpt2-large"

# (prompt texts, continuation texts) -> per sample (sum NLL in nats, token count)
Judge = Callable[[list[str], list[str]], list[tuple[float, int]]]


@dataclass
class Samples:
    tokens: torch.Tensor  # (n, T) continuations, Qwen token ids
    tok_s: float | None  # generation throughput; None for the human reference


def unigram_entropy(ids: Sequence[int]) -> float:
    """Entropy in nats of the token histogram of one sample."""
    counts = np.array(list(Counter(ids).values()), dtype=np.float64)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def distinct_n(ids: Sequence[int], n: int) -> float:
    """Unique n-grams / n-grams in one sample (0 if shorter than ``n``)."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def top_share(ids: Sequence[int]) -> float:
    """Share of the most frequent token in one sample."""
    return max(Counter(ids).values()) / len(ids)


def _sync(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize(device)


def generate_samples(
    model,
    prompts: PromptSet,
    steps: tuple[int, ...] = M3_STEPS,
    vocab_size: int | None = None,
    seed: int = 0,
    batch_size: int = 64,
) -> dict[str, Samples]:
    """Continuations per setting: ``N<n>`` (FlowLM) or ``ancestral``/``greedy``."""
    n_new = prompts.targets.shape[1]
    dev = device_of(model)
    settings: dict[str, int | str] = (
        {f"N{n}": n for n in steps}
        if isinstance(model, FlowLM)
        else {"ancestral": "ancestral", "greedy": "greedy"}
    )
    out = {}
    for name, mode in settings.items():
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        tokens = torch.zeros(prompts.targets.shape, dtype=torch.long)
        _sync(dev)
        t0 = time.perf_counter()
        for idx, batch in group_by_length(prompts.prefixes, batch_size):
            if isinstance(mode, int):
                assert vocab_size is not None
                tokens[idx] = flow_continue(model, batch, n_new, mode, vocab_size, gen)
            else:
                tokens[idx] = ar_continue(
                    model, batch, n_new, sample=mode == "ancestral"
                )
        _sync(dev)
        out[name] = Samples(tokens, tokens.numel() / (time.perf_counter() - t0))
    return out


class Gpt2Judge:
    """GPT-2 Large in bf16: NLL of a continuation given its prompt.

    Prompt and continuation are tokenized separately and joined, so the boundary
    is clean; ``<|endoftext|>`` is prepended so the first token has context.
    """

    def __init__(self, device=None, name: str = JUDGE_NAME, batch_size: int = 16):
        from transformers import AutoModelForCausalLM

        self.device = resolve_device(device)
        self.tok = load_tokenizer(name)
        self.lm = (
            AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )
        self.batch_size = batch_size

    @torch.no_grad()
    def __call__(self, prompts: list[str], conts: list[str]) -> list[tuple[float, int]]:
        bos = self.tok.bos_token_id
        rows = []
        for p, c in zip(prompts, conts, strict=True):
            pi = self.tok(p)["input_ids"]
            ci = self.tok(c)["input_ids"]
            rows.append(([bos, *pi, *ci], 1 + len(pi), len(ci)))
        order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
        result: list[tuple[float, int]] = [(0.0, 0)] * len(rows)
        for s in range(0, len(order), self.batch_size):
            chunk = order[s : s + self.batch_size]
            width = max(len(rows[i][0]) for i in chunk)
            ids = torch.zeros(len(chunk), width, dtype=torch.long)
            mask = torch.zeros(len(chunk), width, dtype=torch.long)
            for r, i in enumerate(chunk):
                ids[r, : len(rows[i][0])] = torch.tensor(rows[i][0])
                mask[r, : len(rows[i][0])] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            logits = self.lm(input_ids=ids, attention_mask=mask).logits.float()
            nll = -logits.log_softmax(-1)[:, :-1].gather(-1, ids[:, 1:, None])[..., 0]
            for r, i in enumerate(chunk):
                _, start, n = rows[i]
                result[i] = (float(nll[r, start - 1 : start - 1 + n].sum()), n)
        return result


def _decode(tokenizer: PreTrainedTokenizerBase, ids: torch.Tensor) -> str:
    text = tokenizer.decode(ids.tolist(), skip_special_tokens=True)
    assert isinstance(text, str)
    return text


def score_samples(
    samples: Samples,
    prompts: PromptSet,
    tokenizer: PreTrainedTokenizerBase,
    judge: Judge,
) -> dict:
    """PPL and diversity statistics (bootstrap CIs over prompts) for one setting."""
    p_text = [_decode(tokenizer, p) for p in prompts.prefixes]
    c_text = [_decode(tokenizer, c) for c in samples.tokens]
    scored = judge(p_text, c_text)
    nll = np.array([s for s, _ in scored])
    count = np.array([n for _, n in scored], dtype=np.float64)
    rows = [c.tolist() for c in samples.tokens]
    flat = samples.tokens.flatten()
    top = flat.mode().values
    return {
        "ppl": exp_ci(bootstrap_ci(nll, count)),
        "entropy": bootstrap_ci([unigram_entropy(r) for r in rows]),
        "distinct2": bootstrap_ci([distinct_n(r, 2) for r in rows]),
        "distinct3": bootstrap_ci([distinct_n(r, 3) for r in rows]),
        "top_share": bootstrap_ci([top_share(r) for r in rows]),
        "top_token": tokenizer.decode([int(top)]),
        "top_token_share": float((flat == top).float().mean()),
        "tok_s": samples.tok_s,
        "judge_tokens": int(count.sum()),
    }


def evaluate_m3(
    samples: dict[str, Samples],
    prompts: PromptSet,
    tokenizer: PreTrainedTokenizerBase,
    judge: Judge,
) -> dict:
    """Scores for every setting plus ``human`` (the true continuations)."""
    human = Samples(prompts.targets, None)
    out = {"human": score_samples(human, prompts, tokenizer, judge)}
    for name, s in samples.items():
        out[name] = score_samples(s, prompts, tokenizer, judge)
    return out
