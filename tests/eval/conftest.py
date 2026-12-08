from typing import Any

import pytest
import torch
from datasets import Dataset

from flowlm.eval import prompts
from flowlm.eval.prompts import PromptSet, sample_prompts
from flowlm.models.flow_lm import FlowLM

VOCAB = 64


class FakeTokenizer:
    """Word-level stand-in: token i is the word ``w<i>``; id 0 is EOS."""

    eos_token_id = 0

    def __len__(self) -> int:
        return VOCAB

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(f"w{i}" for i in ids if not (skip_special_tokens and i == 0))

    def __call__(
        self, texts, add_special_tokens=False, truncation=True, max_length=None
    ):
        batch = [texts] if isinstance(texts, str) else texts
        ids = [[int(w[1:]) for w in t.split()][:max_length] for t in batch]
        return {"input_ids": ids[0] if isinstance(texts, str) else ids}


@pytest.fixture
def tok() -> Any:
    return FakeTokenizer()


@pytest.fixture
def flow(tiny_base) -> FlowLM:
    """Tiny FlowLM (K = 4) with a normal-size head so predictions vary."""
    model = FlowLM(tiny_base, k=4, bidirectional=True).eval()
    torch.nn.init.normal_(model.head.weight, std=0.1)
    return model


@pytest.fixture
def docs() -> Dataset:
    g = torch.Generator().manual_seed(0)
    texts = []
    for _ in range(20):
        ids = torch.randint(1, VOCAB, (200,), generator=g)
        texts.append(" ".join(f"w{i}" for i in ids.tolist()))
    return Dataset.from_dict({"text": texts})


@pytest.fixture
def stream() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, VOCAB, (5000,), generator=g)


@pytest.fixture
def small_prompts(stream) -> PromptSet:
    """12 prefixes of random length 6..12 with the next 8 tokens as targets."""
    return sample_prompts(stream, 12, (6, 12), 8, seed=0, eos_id=0)


@pytest.fixture
def tiny_sizes(monkeypatch):
    """Shrink the M2/M3 prompt sets so they fit the tiny stream and model."""
    monkeypatch.setattr(prompts, "M2_N", 12)
    monkeypatch.setattr(prompts, "M2_PREFIX", (6, 12))
    monkeypatch.setattr(prompts, "M2_TARGET", 8)
    monkeypatch.setattr(prompts, "M3_N", 6)
    monkeypatch.setattr(prompts, "M3_PREFIX", 8)
    monkeypatch.setattr(prompts, "M3_TARGET", 12)
