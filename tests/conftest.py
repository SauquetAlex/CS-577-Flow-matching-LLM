"""Shared fixtures. Slow tests (pretrained model, training) run only with --slow:

uv run pytest          # fast tests only (what CI runs)
uv run pytest --slow   # everything
"""

import pytest
import torch
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from flowlm.device import resolve_device


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", help="also run slow tests")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs the pretrained model or training")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def tiny_config() -> Qwen3_5TextConfig:
    """A tiny Qwen3.5: 3 DeltaNet layers + 1 attention layer, d = 64."""
    return Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        tie_word_embeddings=True,
    )


@pytest.fixture
def tiny_base(tiny_config) -> Qwen3_5ForCausalLM:
    """Randomly initialized tiny model, in eval mode on $FLOWLM_DEVICE (else cpu)."""
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(tiny_config).to(resolve_device()).eval()
