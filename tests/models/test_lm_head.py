import torch
from torch.nn import functional
from transformers import DynamicCache

from flowlm.generation.generate import generate
from flowlm.models import lm_head
from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss

V = 60  # tiny_base has 64 rows: the last 4 play the role of padding rows


def make(base) -> FlowLM:
    return FlowLM(base, k=4, bidirectional=True, output="lm_head", vocab_size=V)


def ids(base) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, V, (2, 15), generator=g).to(base.device)


def test_chunked_lm_head_matches_direct_formulas(monkeypatch):
    monkeypatch.setattr(lm_head, "CHUNK", 3)  # uneven last chunk
    torch.manual_seed(0)
    h = torch.randn(2, 4, 8, requires_grad=True)
    table, y = torch.randn(10, 8), torch.randint(0, 10, (2, 4))
    logits = h @ table.T
    loss = lm_head.cross_entropy(h, table, y)
    ref = functional.cross_entropy(logits.flatten(0, 1), y.flatten())
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(
        torch.autograd.grad(loss, h)[0], torch.autograd.grad(ref, h)[0]
    )
    x1 = lm_head.expected_embedding(h, table)
    torch.testing.assert_close(x1, (h @ table.T).softmax(-1) @ table)
    assert torch.equal(lm_head.argmax_tokens(h, table), logits.argmax(-1))


def test_ce_step_trains_the_trunk_and_leaves_e(tiny_base):
    model, x = make(tiny_base), ids(tiny_base)
    assert not any(n.startswith("head.") for n, _ in model.named_parameters())
    e_before = model.embed.weight.detach().clone()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    g = torch.Generator().manual_seed(0)
    loss = flow_loss(model, x[:, :-4], 3, x[:, -4:], "uniform", g)
    loss.backward()
    layers = tiny_base.model.layers
    for name, p in [
        ("time MLP", model.time_embed.fc2.weight),
        ("attention", layers[3].self_attn.q_proj.weight),
        ("DeltaNet", layers[0].linear_attn.in_proj_qkv.weight),
    ]:
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    opt.step()
    assert torch.equal(model.embed.weight, e_before)


def test_autocast_gives_float32_loss(tiny_base):
    model, x = make(tiny_base), ids(tiny_base)
    with torch.autocast(tiny_base.device.type, torch.bfloat16):
        g = torch.Generator().manual_seed(0)
        loss = flow_loss(model, x[:, :-4], 3, x[:, -4:], "uniform", g)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_denoise_on_cache_matches_predict_and_leaves_cache(tiny_base):
    model, x = make(tiny_base).eval(), ids(tiny_base)
    context, d = x[:, :7], tiny_base.config.hidden_size  # prompt 3 + one canvas
    g = torch.Generator().manual_seed(1)
    x_t = torch.randn((2, 4, d), generator=g).to(model.embed.weight)
    t = torch.full((2,), 0.3, device=x.device)
    cache = DynamicCache(config=tiny_base.config)
    with torch.no_grad():
        model.prefill(context, 3, cache)
        first = model.denoise(cache, 3, x_t, t)
        again = model.denoise(cache, 3, x_t, t)  # every Euler step: same context
        ref = model.predict(context, 3, x_t, t)
    assert cache.get_seq_length() == 7
    torch.testing.assert_close(again.hidden, first.hidden)
    torch.testing.assert_close(first.hidden, ref.hidden, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(first.x1_hat, ref.x1_hat, rtol=1e-3, atol=1e-4)


def test_generate_decodes_with_the_lm_head(tiny_base):
    # One canvas, one step: the tokens are the argmax logits from pure noise.
    torch.nn.init.normal_(tiny_base.model.embed_tokens.weight)
    model = make(tiny_base).eval()
    prompt, e = ids(tiny_base)[:, :7], model.embed.weight
    out = generate(model, prompt, 1, 1, V, torch.Generator().manual_seed(1))
    g = torch.Generator().manual_seed(1)
    x0 = model.noise_std * torch.randn((2, 4, e.shape[1]), generator=g).to(e)
    with torch.no_grad():
        pred = model.predict(prompt, 3, x0, torch.zeros(2, device=e.device))
    expected = (pred.hidden @ e[:V].T).argmax(-1)
    assert expected.unique().numel() > 1
    assert torch.equal(out, expected)
