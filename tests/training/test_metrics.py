import torch

from flowlm.models.flow_lm import FlowLM
from flowlm.training.metrics import EVAL_TS, evaluate_at_t, format_eval


class StubTokenizer:
    def __len__(self) -> int:
        return 64

    def decode(self, ids) -> str:
        return f"<{int(ids)}>"


def test_evaluate_at_t_dict_and_format(tiny_base):
    model = FlowLM(tiny_base, k=4, bidirectional=True).eval()
    ids = torch.randint(0, 64, (2, 11), generator=torch.Generator().manual_seed(0))
    ids = ids.to(tiny_base.device)
    out = evaluate_at_t(model, ids[:, :-4], 3, ids[:, -4:], StubTokenizer())  # ty: ignore[invalid-argument-type]
    rows = out["per_t"]
    assert [r["t"] for r in rows] == list(EVAL_TS)
    for r in rows:
        assert 0 <= r["acc"] <= 1 and r["loss_ratio"] > 0
    assert rows[0]["input_acc"] is None and rows[0]["top_token"].startswith("<")
    assert all(r["top_token"] is None and r["top_share"] is None for r in rows[1:])
    assert all(0 <= r["input_acc"] <= 1 for r in rows[1:])
    line = format_eval(out)
    assert line.count(" | ") == len(EVAL_TS) - 1
    assert line.startswith("t=0.0: loss x") and "top token '<" in line
    assert "t=0.9:" in line and "(input " in line
