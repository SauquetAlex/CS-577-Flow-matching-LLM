import json

import pytest
import torch

from flowlm.models.flow_lm import FlowLM
from flowlm.training import train as train_mod
from flowlm.training.loss import flow_loss


class StubTokenizer:
    def __len__(self) -> int:
        return 64

    def decode(self, ids) -> str:
        return f"<{int(ids)}>"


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


def test_train_loop_logs_and_checkpoints(tmp_path, tiny_base, monkeypatch):
    stream = torch.randint(0, 64, (4000,), generator=torch.Generator().manual_seed(0))
    monkeypatch.setattr(
        train_mod, "load_text_model", lambda *a, **k: (tiny_base, StubTokenizer())
    )
    monkeypatch.setattr(train_mod, "openwebtext", lambda *a, **k: None)
    monkeypatch.setattr(train_mod, "tokenize_to_stream", lambda *a, **k: stream)
    cfg = train_mod.TrainConfig(
        k=4,
        bidirectional=True,
        deltanet_backward=True,
        window_len=32,
        tokens_per_batch=128,
        eval_tokens=64,
        steps=4,
        warmup_steps=1,
        log_every=2,
        save_every=2,
        grad_ckpt=True,
        check_updates=True,
        out_dir=str(tmp_path / "run"),
        log_jsonl=str(tmp_path / "run" / "train.jsonl"),
    )
    model = train_mod.train(cfg)

    rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "train.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in rows] == [1, 2, 4]
    for key in ("loss", "lr", "tok_s", "elapsed_s", "gate_mean_abs", "gate_max_abs"):
        assert key in rows[0]
    assert len(rows[0]["per_t"]) == 5 and rows[0]["gate_mean_abs"] > 0
    assert rows[-1]["gate_max_abs"] > 0  # the gate trains (new-param lr)
    assert (tmp_path / "run" / "model.pt").exists()
    step = torch.load(tmp_path / "run" / "step_2.pt", weights_only=True)
    assert step["step"] == 2 and not (tmp_path / "run" / "step_4.pt").exists()
    assert all(v.dtype == torch.bfloat16 for v in step["model"].values())
    assert model.embed.weight.requires_grad is False


def test_new_params_get_their_own_lr_group():
    assert all(
        train_mod.is_new_param(n)
        for n in (
            "head.weight",
            "time_embed.fc1.bias",
            "base.model.layers.0.linear_attn.gate",
        )
    )
    assert not train_mod.is_new_param(
        "base.model.layers.0.linear_attn.deltanet.in_proj_qkv.weight"
    )
