import pytest
import torch

from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss


@pytest.mark.slow
def test_overfits_one_batch(tiny_base):
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True)
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 64, (2, 3 + 2 * 4 + 4), generator=g).to(tiny_base.device)
    context, canvas = tokens[:, :-4], tokens[:, -4:]  # prompt 3, 2 finished, 1 noisy
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)

    losses = []
    for _ in range(300):
        g.manual_seed(1)  # same t and noise every step: one fixed batch
        loss = flow_loss(model, context, 3, canvas, "uniform", g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.01 * losses[0]
