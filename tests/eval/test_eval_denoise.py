import torch

from flowlm.eval.denoise import Denoise, eval_batches, evaluate_m1


def test_m1_structure_and_ranges(flow, tok, stream):
    res = evaluate_m1(flow, tok, stream, ts=(0.0, 0.5, 0.9), n_batches=2)
    assert [e["t"] for e in res["per_t"]] == [0.0, 0.5, 0.9]
    first, mid, _ = res["per_t"]
    assert first["input_acc"] is None and first["top_token"] is not None
    assert 0 < first["top_share"] <= 1
    assert mid["top_token"] is None
    for e in res["per_t"]:
        assert 0 <= e["acc"]["mean"] <= 1
        assert e["acc"]["lo"] <= e["acc"]["mean"] <= e["acc"]["hi"]
        assert e["loss_ratio"]["mean"] > 0


def test_m1_deterministic(flow, tok, stream):
    a = evaluate_m1(flow, tok, stream, ts=(0.5,), n_batches=2)
    b = evaluate_m1(flow, tok, stream, ts=(0.5,), n_batches=2)
    assert a == b


def test_equal_info_t_hits_half_input_accuracy(flow, tok, stream):
    d = Denoise(flow, tok, eval_batches(stream, flow.k, n_batches=3))
    t_star = d.equal_info_t()
    assert t_star is not None and 0 < t_star < 1
    assert abs(d.input_acc(t_star).mean() - 0.5) < 0.1
    # Input accuracy rises with t.
    assert d.input_acc(0.2).mean() < d.input_acc(0.8).mean()


def test_input_acc_is_perfect_without_noise(flow, tok, stream):
    d = Denoise(flow, tok, eval_batches(stream, flow.k, n_batches=1))
    d.items = [(c, p, y, x1, torch.zeros_like(x0)) for c, p, y, x1, x0 in d.items]
    assert d.input_acc(0.5).min() == 1.0


def test_equal_info_none_when_unreachable(flow, tok, stream):
    d = Denoise(flow, tok, eval_batches(stream, flow.k, n_batches=1))
    d.items = [(c, p, y, x1, 1e6 * x0) for c, p, y, x1, x0 in d.items]
    assert d.equal_info_t() is None
