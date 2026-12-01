import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from flowlm.flow_model import BackwardDeltaNet, FlowLM, canvas_mask
from flowlm.model import load_text_config, load_text_model


def _grid(rows: list[str]) -> torch.Tensor:
    return torch.tensor([[c == "x" for c in r.split()] for r in rows])


def test_mask_matches_hand_drawn_examples():
    # K=2, prompt of 1: P1 | C1a C1b | C2a C2b
    assert torch.equal(
        canvas_mask(1, 5, k=2, bidirectional=True),
        _grid(
            [
                "x . . . .",
                "x x x . .",
                "x x x . .",
                "x x x x x",
                "x x x x x",
            ]
        ),
    )
    # K=2, prompt of 2 (causal prompt): P1 P2 | C1a C1b | C2a C2b
    assert torch.equal(
        canvas_mask(2, 6, k=2, bidirectional=True),
        _grid(
            [
                "x . . . . .",
                "x x . . . .",
                "x x x x . .",
                "x x x x . .",
                "x x x x x x",
                "x x x x x x",
            ]
        ),
    )
    # Switch off: plain causal.
    assert torch.equal(
        canvas_mask(2, 6, k=2, bidirectional=False), torch.ones(6, 6).tril().bool()
    )


def test_causal_clean_canvas_reproduces_base_model():
    # Causal mask + clean canvas (x_t = E[y]) + e(t) = 0 at init must give the
    # pretrained model's hidden states, so the canvas path doesn't alter it.
    base, tok = load_text_model()
    model = FlowLM(base, k=4, bidirectional=False)
    ids = tok(
        "The quick brown fox jumps over the lazy dog near the river bank today.",
        return_tensors="pt",
    ).input_ids.to(base.device)
    prompt_len, k = 3, 4
    s = ids.shape[1] - k - (ids.shape[1] - k - prompt_len) % k  # whole canvases
    context, canvas = ids[:, :s], ids[:, s : s + k]
    with torch.no_grad():
        out = model(
            context, prompt_len, model.embed(canvas), torch.ones(1, device=base.device)
        )
        ref = base.model(input_ids=ids[:, : s + k]).last_hidden_state[:, -k:]
    torch.testing.assert_close(out, model.head(ref), rtol=1e-4, atol=1e-4)


def test_backward_deltanet_reads_only_the_noisy_canvas():
    config = load_text_config()
    torch.manual_seed(0)
    # HF types `config` as Qwen3_5Config, but its own decoder passes the text config.
    deltanet = Qwen3_5GatedDeltaNet(config, layer_idx=0)  # ty: ignore[invalid-argument-type]
    layer = BackwardDeltaNet(deltanet, k=4)
    nn.init.normal_(layer.gate)  # nonzero so the backward read shows up
    layer.active = True
    # prompt 0..2 | finished 3..6 | finished 7..10 | noisy 11..14
    x = torch.randn(1, 15, config.hidden_size)

    def changed_when_perturbing(q: int) -> torch.Tensor:
        x2 = x.clone()
        x2[0, q] += 1.0
        with torch.no_grad():
            return (layer(x2) - layer(x))[0].abs().amax(-1) > 1e-4

    c = changed_when_perturbing(13)  # third token of the noisy canvas
    assert not c[:11].any()  # nothing before the noisy canvas
    assert c[11:].all()  # its earlier tokens too: read backward

    c = changed_when_perturbing(9)  # third token of a finished canvas
    assert not c[:9].any()  # finished canvases are read forward only
    assert c[9:].all()
