import numpy as np
import torch

from flowlm.eval.canvas_acc import canvas_hits, device_of, evaluate_m2, summarize
from flowlm.eval.prompts import sample_prompts
from flowlm.generation.generate import generate


def test_summarize_hand_example():
    hits = np.array(
        [[1, 0, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 1]], dtype=bool
    )
    s = summarize(hits)
    assert s["acc"]["mean"] == 0.5625
    assert s["per_position"]["mean"] == [1.0, 0.25, 0.5, 0.5]
    assert s["acc"]["lo"] <= 0.5625 <= s["acc"]["hi"]


def test_flow_hits_match_direct_generation(flow, stream):
    ps = sample_prompts(stream, 6, 8, 8, seed=0)  # one length: a single batch
    hits = canvas_hits(flow, ps, 2, vocab_size=64)
    assert hits.shape == (6, 8) and hits.dtype == bool
    gen = torch.Generator().manual_seed(0)
    prefixes = torch.stack(ps.prefixes).to(device_of(flow))
    pred = generate(flow, prefixes, 2, 2, 64, gen)[:, :8].cpu()
    assert np.array_equal(hits, (pred == ps.targets).numpy())


def test_flow_hits_deterministic_and_seed_dependent(flow, small_prompts):
    a = canvas_hits(flow, small_prompts, 2, 64, seed=0)
    b = canvas_hits(flow, small_prompts, 2, 64, seed=0)
    c = canvas_hits(flow, small_prompts, 2, 64, seed=5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c) or a.all() or not a.any()


def test_evaluate_m2_keys_flow(flow, small_prompts):
    res = evaluate_m2(flow, small_prompts, 64, steps=(1, 2))
    assert set(res) == {"N1", "N2"}
    assert len(res["N1"]["per_position"]["mean"]) == 8


def test_base_greedy_is_deterministic_and_ancestral_is_seeded(tiny_base, small_prompts):
    g1 = canvas_hits(tiny_base, small_prompts, "greedy", 64, seed=0)
    g2 = canvas_hits(tiny_base, small_prompts, "greedy", 64, seed=9)
    assert np.array_equal(g1, g2)
    a1 = canvas_hits(tiny_base, small_prompts, "ancestral", 64, seed=0)
    a2 = canvas_hits(tiny_base, small_prompts, "ancestral", 64, seed=0)
    assert a1.shape == (12, 8) and np.array_equal(a1, a2)
    res = evaluate_m2(tiny_base, small_prompts, 64)
    assert set(res) == {"ancestral", "greedy"}
