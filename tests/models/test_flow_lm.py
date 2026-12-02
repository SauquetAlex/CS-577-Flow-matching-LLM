import torch

from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss


def test_causal_clean_canvas_reproduces_base_model(tiny_base):
    # Causal mask + clean canvas (x_t = E[y]) + e(t) = 0 at init must give the
    # base model's hidden states: the canvas path doesn't alter the model.
    model = FlowLM(tiny_base, k=4, bidirectional=False)
    dev = tiny_base.device
    ids = torch.randint(
        0, 64, (2, 3 + 2 * 4 + 4), generator=torch.Generator().manual_seed(0)
    ).to(dev)
    context, canvas = ids[:, :-4], ids[:, -4:]  # prompt 3 | 2 finished | 1 canvas
    with torch.no_grad():
        out = model(context, 3, model.embed(canvas), torch.ones(2, device=dev))
        ref = tiny_base.model(input_ids=ids).last_hidden_state[:, -4:]
    torch.testing.assert_close(out, model.head(ref), rtol=1e-4, atol=1e-5)


def test_input_rescale_off_skips_scale_input(tiny_base):
    t = torch.full((2,), 0.3, device=tiny_base.device)
    x = torch.randn(2, 4, 64, device=tiny_base.device)
    on = FlowLM(tiny_base, k=4, bidirectional=False)
    off = FlowLM(tiny_base, k=4, bidirectional=False, input_rescale=False)
    off.time_embed = on.time_embed
    e_t = on.time_embed(t)[:, None, :]
    torch.testing.assert_close(off.canvas_input(x, t), x + e_t)
    torch.testing.assert_close(on.canvas_input(x, t), on.scale_input(x, t) + e_t)


def test_grad_ckpt_gradients_match_for_backward_deltanet(tiny_base):
    # Under checkpointing, layers are recomputed in backward(); the backward
    # DeltaNet read must still be active then, or the gate gets no gradient.
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True).train()
    for name, param in model.named_parameters():
        if name.endswith(".gate"):
            torch.nn.init.normal_(param)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    ids = torch.randint(0, 64, (2, 15), generator=torch.Generator().manual_seed(0))
    ids = ids.to(tiny_base.device)

    def grads() -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        g = torch.Generator().manual_seed(1)
        flow_loss(model, ids[:, :-4], 3, ids[:, -4:], "uniform", g).backward()
        return {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }

    ref = grads()
    model.enable_grad_ckpt()
    ckpt = grads()
    assert ref.keys() == ckpt.keys()
    assert any(n.endswith(".gate") for n in ckpt)
    for name in ref:
        torch.testing.assert_close(
            ckpt[name], ref[name], rtol=1e-4, atol=1e-6, msg=name
        )
    assert ref[next(n for n in ref if n.endswith(".gate"))].abs().sum() > 0
