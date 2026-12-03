from dataclasses import asdict
from typing import Any

import torch

from flowlm.generation.generate import generate
from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss
from flowlm.training.metrics import evaluate_at_t, format_eval
from flowlm.training.train import TrainConfig, load_init


def make(base, self_cond=True) -> Any:
    kw: Any = {"bidirectional": True, "output": "lm_head", "vocab_size": 60}
    return FlowLM(base, k=4, self_cond=self_cond, **kw)


def ids(base) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 60, (2, 15), generator=g).to(base.device)


def test_guess_is_ignored_at_init_and_used_after(tiny_base):
    model, x = make(tiny_base).eval(), ids(tiny_base)
    x_t = torch.randn(2, 4, tiny_base.config.hidden_size).to(model.embed.weight)
    t, guess = torch.full((2,), 0.3, device=x.device), torch.ones_like(x_t)
    with torch.no_grad():
        plain = model.predict(x[:, :7], 3, x_t, t).hidden
        assert torch.equal(model.predict(x[:, :7], 3, x_t, t, guess).hidden, plain)
        torch.nn.init.normal_(model.self_cond.weight)
        assert not torch.equal(model.predict(x[:, :7], 3, x_t, t, guess).hidden, plain)
        assert torch.equal(model.predict(x[:, :7], 3, x_t, t).hidden, plain)


def test_training_uses_the_guess_in_half_the_batches(tiny_base):
    model, x = make(tiny_base), ids(tiny_base)
    tiny_base.model.gradient_checkpointing_enable({"use_reentrant": False})
    g = torch.Generator().manual_seed(0)
    used = 0
    for _ in range(40):
        model.zero_grad()
        flow_loss(model, x[:, :-4], 3, x[:, -4:], "uniform", g).backward()
        grad = model.self_cond.weight.grad
        used += grad is not None and bool(grad.abs().sum() > 0)
        assert model.time_embed.fc2.weight.grad.abs().sum() > 0
    assert 8 < used < 32


def test_generation_feeds_the_guess_back_with_and_without_cache(tiny_base):
    torch.nn.init.normal_(tiny_base.model.embed_tokens.weight)
    model, prompt = make(tiny_base).eval(), ids(tiny_base)[:, :7]

    def run(use_cache):
        g = torch.Generator().manual_seed(1)
        return generate(model, prompt, 3, 4, 60, g, use_cache)

    off = run(True)
    torch.nn.init.normal_(model.self_cond.weight)
    on = run(True)
    assert not torch.equal(on, off)
    assert torch.equal(on, run(False))


def test_init_from_old_checkpoint_keeps_its_weights(tmp_path, tiny_base):
    cfg = TrainConfig(k=4, output="lm_head", self_cond=True)
    old = make(tiny_base, self_cond=False)
    torch.nn.init.normal_(old.time_embed.fc2.weight)
    saved = {n: p.clone() for n, p in old.state_dict().items()}
    # like a checkpoint from before this option existed
    config = {k: v for k, v in asdict(cfg).items() if k != "self_cond"}
    path = tmp_path / "model.pt"
    torch.save({"config": config, "step": 5, "model": saved}, path)
    new = make(tiny_base)
    with torch.no_grad():
        for p in new.parameters():
            p.add_(1.0)
    load_init(path, cfg, new)
    for n, p in saved.items():
        assert torch.equal(new.state_dict()[n], p), n


def test_progress_eval_reports_the_second_pass(tiny_base):
    class StubTokenizer:
        def __len__(self):
            return 60

        def decode(self, ids):
            return "x"

    model, x = make(tiny_base).eval(), ids(tiny_base)
    tok: Any = StubTokenizer()
    d = evaluate_at_t(model, x[:, :-4], 3, x[:, -4:], tok)
    assert all(r["acc_sc"] == r["acc"] for r in d["per_t"])  # zero-init: no effect
    assert " sc " in format_eval(d)
