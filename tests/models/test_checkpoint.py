import pytest
import torch

from flowlm.models import checkpoint
from flowlm.models.flow_lm import FlowLM
from flowlm.training.train import trainable_state

CFG = {
    "model": "tiny",
    "dtype": "float32",
    "k": 4,
    "bidirectional": True,
    "deltanet_backward": True,
    "noise_scale": 8.0,
}


@pytest.fixture
def fake_hub(monkeypatch, tiny_base):
    monkeypatch.setattr(
        checkpoint, "load_text_model", lambda *a, **k: (tiny_base, "tok")
    )


def test_loads_trainable_only_step_file(tmp_path, tiny_base, fake_hub):
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True)
    for name, p in model.named_parameters():
        if name.endswith(".gate"):
            torch.nn.init.normal_(p)
    state = trainable_state(model)
    assert not any("embed_tokens" in k or "lm_head" in k for k in state)
    torch.save({"config": CFG, "step": 5, "model": state}, tmp_path / "step_5.pt")
    expected = {k: v.float() for k, v in state.items()}

    loaded, tok, cfg = checkpoint.load_checkpoint(tmp_path / "step_5.pt")
    assert tok == "tok" and cfg["k"] == 4 and loaded.input_rescale
    for k, p in loaded.named_parameters():
        if k in expected:
            torch.testing.assert_close(p.detach().cpu(), expected[k], rtol=0, atol=0)


def test_loads_full_model_from_run_dir_with_new_config_keys(
    tmp_path, tiny_base, fake_hub
):
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True)
    cfg = {**CFG, "no_input_rescale": True}
    torch.save(
        {"config": cfg, "step": 1, "model": model.state_dict()}, tmp_path / "model.pt"
    )
    loaded, _, _ = checkpoint.load_checkpoint(tmp_path)
    assert not loaded.input_rescale


def test_rejects_checkpoint_missing_other_keys(tmp_path, tiny_base, fake_hub):
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True)
    state = trainable_state(model)
    del state["head.weight"]
    torch.save({"config": CFG, "step": 1, "model": state}, tmp_path / "step_1.pt")
    with pytest.raises(RuntimeError, match="head.weight"):
        checkpoint.load_checkpoint(tmp_path / "step_1.pt")
