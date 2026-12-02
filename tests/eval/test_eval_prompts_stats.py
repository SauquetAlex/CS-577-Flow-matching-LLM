import numpy as np
import torch

from flowlm.eval import prompts
from flowlm.eval.prompts import group_by_length, sample_prompts
from flowlm.eval.stats import bootstrap_ci, exp_ci


def test_bootstrap_mean_is_deterministic_and_brackets_estimate():
    x = np.random.default_rng(0).normal(size=200)
    a, b = bootstrap_ci(x), bootstrap_ci(x)
    assert a == b
    assert a["lo"] < a["mean"] < a["hi"]
    assert abs(a["mean"] - x.mean()) < 1e-12


def test_bootstrap_columns_and_ratio():
    x = np.random.default_rng(0).normal(size=(50, 3))
    ci = bootstrap_ci(x)
    assert len(ci["mean"]) == len(ci["lo"]) == len(ci["hi"]) == 3
    ratio = bootstrap_ci(np.array([2.0, 4.0]), np.array([1.0, 3.0]))
    assert ratio["mean"] == 6 / 4  # token-weighted, not a mean of ratios
    assert exp_ci({"mean": 0.0})["mean"] == 1.0


def test_bootstrap_constant_has_zero_width():
    ci = bootstrap_ci(np.full(20, 3.0))
    assert ci == {"mean": 3.0, "lo": 3.0, "hi": 3.0}


def test_sample_prompts_shapes_ranges_and_no_eos(stream):
    ps = sample_prompts(stream, 30, (6, 12), 8, seed=0, eos_id=0)
    assert len(ps) == 30 and ps.targets.shape == (30, 8)
    assert all(6 <= len(p) <= 12 for p in ps.prefixes)
    assert not any((p == 0).any() for p in ps.prefixes)
    assert not (ps.targets == 0).any()


def test_sample_prompts_are_contiguous_in_stream(stream):
    ps = sample_prompts(stream, 5, 6, 4, seed=3)
    text = stream.tolist()
    for p, t in zip(ps.prefixes, ps.targets, strict=True):
        joined = p.tolist() + t.tolist()
        assert any(text[i : i + 10] == joined for i in range(len(text) - 9))


def test_sample_prompts_deterministic_and_head_is_prefix(stream):
    a = sample_prompts(stream, 10, (6, 12), 8, seed=0)
    b = sample_prompts(stream, 4, (6, 12), 8, seed=0)
    c = sample_prompts(stream, 10, (6, 12), 8, seed=1)
    assert torch.equal(a.targets[:4], b.targets)
    assert all(
        torch.equal(x, y) for x, y in zip(a.head(4).prefixes, b.prefixes, strict=True)
    )
    assert not torch.equal(a.targets, c.targets)


def test_group_by_length_covers_everything_once(small_prompts):
    groups = group_by_length(small_prompts.prefixes, batch_size=3)
    seen = sorted(i for idx, _ in groups for i in idx)
    assert seen == list(range(len(small_prompts)))
    for idx, batch in groups:
        assert len(idx) <= 3
        for row, i in zip(batch, idx, strict=True):
            assert torch.equal(row, small_prompts.prefixes[i])


def test_eval_stream_and_prompt_sets_are_cached(tok, docs, tiny_sizes, tmp_path):
    calls = []

    def loader():
        calls.append(1)
        return docs

    s1 = prompts.eval_stream(tok, tmp_path, loader=loader)
    s2 = prompts.eval_stream(tok, tmp_path, loader=loader)
    assert calls == [1] and torch.equal(s1, s2)
    assert int((s1 == 0).sum()) == len(docs)  # one EOS per document
    a = prompts.m2_prompts(s1, 0, tmp_path)
    b = prompts.m2_prompts(s1 + 0, 0, tmp_path, n=5)  # served from the cache file
    assert len(a) == 12 and len(b) == 5
    assert torch.equal(a.targets[:5], b.targets)
    assert prompts.m3_prompts(s1, 0, tmp_path).targets.shape == (6, 12)
