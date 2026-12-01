import torch

from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss


def test_one_training_step(tiny_base):
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 64, (2, 15), generator=g).to(tiny_base.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    e_before = model.embed.weight.detach().clone()

    loss = flow_loss(model, ids[:, :-4], 3, ids[:, -4:], "logit_normal", g)
    loss.backward()
    opt.step()

    assert torch.isfinite(loss)
    layers = tiny_base.model.layers
    for name, p in [
        ("output head", model.head.weight),
        ("time MLP", model.time_embed.fc2.weight),
        ("attention", layers[3].self_attn.q_proj.weight),
        ("DeltaNet", layers[0].linear_attn.deltanet.in_proj_qkv.weight),
        ("backward gate", layers[0].linear_attn.gate),
    ]:
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert torch.equal(model.embed.weight, e_before)  # E is frozen
