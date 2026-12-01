import pytest
import torch

from flowlm.models.base import load_text_model

pytestmark = pytest.mark.slow  # downloads the 0.8B model


@pytest.fixture(scope="module")
def model_and_tokenizer():
    return load_text_model()  # device: $FLOWLM_DEVICE (shell or .env), else cpu


def test_embeddings_tied(model_and_tokenizer):
    # The flow target is E[y]; E is also the LM head.
    model, _ = model_and_tokenizer
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_text_only(model_and_tokenizer):
    model, _ = model_and_tokenizer
    names = [n for n, _ in model.named_modules()]
    assert not any("visual" in n or "mtp" in n for n in names)


def test_pretrained_weights_loaded(model_and_tokenizer):
    model, tok = model_and_tokenizer
    ids = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids.to(model.device)).logits[0, -1]
    paris = tok(" Paris", add_special_tokens=False).input_ids[0]
    assert logits.argmax().item() == paris
