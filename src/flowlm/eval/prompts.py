"""Held-out prompts: prefixes and true continuations from OWT shard 79.

The shard is tokenized once into a stream (cached under ``runs/eval_cache``);
prompt sets are drawn from it with fixed seeds and cached too. A set's first
``n`` items do not depend on how many were drawn, so ``head(n)`` is the
``--quick`` subset. Windows containing EOS are rejected (no document boundary
inside a prefix or its continuation).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from flowlm.data.sources import openwebtext, tokenize_to_stream

EVAL_SHARD = 79
EVAL_DOCS = 2000
CACHE_DIR = Path("runs/eval_cache")
M2_N, M2_PREFIX, M2_TARGET, M2_SEED = 500, (64, 256), 16, 1
M3_N, M3_PREFIX, M3_TARGET, M3_SEED = 128, 64, 128, 2


@dataclass
class PromptSet:
    prefixes: list[torch.Tensor]  # n tensors of shape (P_i,), int64
    targets: torch.Tensor  # (n, T) the true next tokens

    def __len__(self) -> int:
        return len(self.prefixes)

    def head(self, n: int) -> PromptSet:
        return PromptSet(self.prefixes[:n], self.targets[:n])


def _cached(path: Path, make: Callable):
    if path.exists():
        return torch.load(path, weights_only=True)
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path)
    return value


def eval_stream(
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: Path = CACHE_DIR,
    shard: int = EVAL_SHARD,
    num_docs: int = EVAL_DOCS,
    loader: Callable[[], Dataset] | None = None,
) -> torch.Tensor:
    """EOS-joined token stream of the first ``num_docs`` docs of the eval shard."""
    loader = loader or (lambda: openwebtext(shard, num_docs))
    path = Path(cache_dir) / f"stream_s{shard}_d{num_docs}.pt"
    return _cached(path, lambda: tokenize_to_stream(loader(), tokenizer))


def sample_prompts(
    stream: torch.Tensor,
    n: int,
    prefix_len: int | tuple[int, int],
    target_len: int,
    seed: int,
    eos_id: int | None = None,
) -> PromptSet:
    """``n`` (prefix, next ``target_len`` tokens) pairs at random stream offsets.

    ``prefix_len`` is a fixed length or an inclusive ``(lo, hi)`` range.
    """
    lo, hi = (prefix_len, prefix_len) if isinstance(prefix_len, int) else prefix_len
    g = torch.Generator().manual_seed(seed)
    prefixes, targets = [], []
    for _ in range(n):
        p = int(torch.randint(lo, hi + 1, (1,), generator=g))
        for _ in range(10_000):
            s = int(
                torch.randint(0, len(stream) - p - target_len + 1, (1,), generator=g)
            )
            window = stream[s : s + p + target_len].long()
            if eos_id is None or not (window == eos_id).any():
                break
        else:
            raise ValueError("no EOS-free window found; is the stream too short?")
        prefixes.append(window[:p])
        targets.append(window[p:])
    return PromptSet(prefixes, torch.stack(targets))


def _cached_set(path: Path, make: Callable[[], PromptSet], n: int) -> PromptSet:
    """The cached set (plain tensors on disk), or ``make()`` saved then returned."""

    def to_dict() -> dict:
        full = make()
        return {"prefixes": full.prefixes, "targets": full.targets}

    d = _cached(path, to_dict)
    return PromptSet(d["prefixes"], d["targets"]).head(n)


def m2_prompts(stream, eos_id=None, cache_dir: Path = CACHE_DIR, n=None) -> PromptSet:
    """M2: 1,000 prefixes of random length in [64, 256], target = next 16 tokens."""
    return _cached_set(
        Path(cache_dir) / "m2_prompts.pt",
        lambda: sample_prompts(stream, M2_N, M2_PREFIX, M2_TARGET, M2_SEED, eos_id),
        n or M2_N,
    )


def m3_prompts(stream, eos_id=None, cache_dir: Path = CACHE_DIR, n=None) -> PromptSet:
    """M3: 256 prefixes of 64 tokens, target = the true next 128 tokens."""
    return _cached_set(
        Path(cache_dir) / "m3_prompts.pt",
        lambda: sample_prompts(stream, M3_N, M3_PREFIX, M3_TARGET, M3_SEED, eos_id),
        n or M3_N,
    )


def group_by_length(
    prefixes: list[torch.Tensor], batch_size: int
) -> list[tuple[list[int], torch.Tensor]]:
    """Equal-length batches (no padding support) as ``(indices, (B, P))``."""
    by_len: dict[int, list[int]] = {}
    for i, p in enumerate(prefixes):
        by_len.setdefault(len(p), []).append(i)
    out = []
    for length in sorted(by_len):
        ids = by_len[length]
        for s in range(0, len(ids), batch_size):
            chunk = ids[s : s + batch_size]
            out.append((chunk, torch.stack([prefixes[i] for i in chunk])))
    return out
