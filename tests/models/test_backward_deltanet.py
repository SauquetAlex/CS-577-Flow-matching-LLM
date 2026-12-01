import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from flowlm.models.backward_deltanet import BackwardDeltaNet


def test_backward_deltanet_reads_only_the_noisy_canvas(tiny_config):
    torch.manual_seed(0)
    deltanet = Qwen3_5GatedDeltaNet(tiny_config, layer_idx=0)
    layer = BackwardDeltaNet(deltanet, k=4)
    nn.init.normal_(layer.gate)  # nonzero so the backward read shows up
    layer.active = True
    # prompt 0..2 | finished 3..6 | finished 7..10 | noisy 11..14
    x = torch.randn(1, 15, tiny_config.hidden_size)

    def changed_when_perturbing(q: int) -> torch.Tensor:
        x2 = x.clone()
        x2[0, q] += 1.0
        with torch.no_grad():
            return (layer(x2) - layer(x))[0].abs().amax(-1) > 1e-5

    c = changed_when_perturbing(13)  # third token of the noisy canvas
    assert not c[:11].any()  # nothing before the noisy canvas
    assert c[11:].all()  # its earlier tokens too: read backward

    c = changed_when_perturbing(9)  # third token of a finished canvas
    assert not c[:9].any()  # finished canvases are read forward only
    assert c[9]
