import math

import torch

from flowlm.eval.genppl import (
    Samples,
    distinct_n,
    evaluate_m3,
    generate_samples,
    score_samples,
    top_share,
    unigram_entropy,
)


def const_judge(prompts, conts):
    """2 nats per token: PPL e^2 for any sample."""
    return [(2.0 * len(c.split()), len(c.split())) for c in conts]


def test_entropy_hand_examples():
    assert unigram_entropy([1, 1, 1, 1]) == 0.0
    assert math.isclose(unigram_entropy([1, 2, 3, 4]), math.log(4))
    assert math.isclose(unigram_entropy([1, 1, 2, 2]), math.log(2))


def test_distinct_n_hand_examples():
    assert distinct_n([1, 2, 3, 4], 2) == 1.0
    assert distinct_n([1, 1, 1, 1], 2) == 1 / 3
    assert distinct_n([1, 2, 1, 2, 1], 3) == 2 / 3  # (1,2,1), (2,1,2), (1,2,1)
    assert distinct_n([1, 2], 3) == 0.0


def test_top_share():
    assert top_share([5, 5, 5, 7]) == 0.75
    assert top_share([1, 2, 3, 4]) == 0.25


def test_score_samples_with_mock_judge(tok, small_prompts):
    samples = Samples(torch.tensor([[1, 2, 3, 4]] * 4 + [[7, 7, 7, 7]] * 4), 123.0)
    ps = small_prompts.head(8)
    res = score_samples(samples, ps, tok, const_judge)
    assert math.isclose(res["ppl"]["mean"], math.exp(2))
    assert res["judge_tokens"] == 32
    assert res["tok_s"] == 123.0
    assert res["top_token"] == "w7" or res["top_token"] == "w1"  # tied counts
    assert math.isclose(res["entropy"]["mean"], math.log(4) / 2)
    assert res["top_share"]["mean"] == (0.25 + 1.0) / 2


def test_generate_samples_flow_shapes_determinism_and_speed(flow):
    ps = torch.randint(1, 64, (6, 8), generator=torch.Generator().manual_seed(0))
    from flowlm.eval.prompts import PromptSet

    prompts = PromptSet(list(ps), torch.zeros(6, 12, dtype=torch.long))
    a = generate_samples(flow, prompts, steps=(1, 2), vocab_size=64)
    b = generate_samples(flow, prompts, steps=(1, 2), vocab_size=64)
    assert set(a) == {"N1", "N2"}
    assert a["N2"].tokens.shape == (6, 12)
    assert torch.equal(a["N2"].tokens, b["N2"].tokens)
    assert (a["N1"].tok_s or 0) > 0


def test_generate_samples_base(tiny_base):
    from flowlm.eval.prompts import PromptSet

    ids = torch.randint(1, 64, (4, 8), generator=torch.Generator().manual_seed(0))
    prompts = PromptSet(list(ids), torch.zeros(4, 10, dtype=torch.long))
    out = generate_samples(tiny_base, prompts)
    assert set(out) == {"ancestral", "greedy"}
    assert out["greedy"].tokens.shape == (4, 10)
    again = generate_samples(tiny_base, prompts)
    assert torch.equal(out["ancestral"].tokens, again["ancestral"].tokens)
    assert torch.equal(out["greedy"].tokens, again["greedy"].tokens)


def test_evaluate_m3_includes_human(tok, small_prompts):
    samples = {"N4": Samples(small_prompts.targets.clone(), 10.0)}
    res = evaluate_m3(samples, small_prompts, tok, const_judge)
    assert set(res) == {"human", "N4"}
    assert res["human"]["tok_s"] is None
    assert res["human"]["entropy"] == res["N4"]["entropy"]


def test_gpt2_judge_nll_matches_manual_scoring(tok):
    from transformers import GPT2Config, GPT2LMHeadModel

    from flowlm.eval.genppl import Gpt2Judge

    torch.manual_seed(0)
    lm = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=64,
            n_embd=32,
            n_layer=2,
            n_head=2,
            bos_token_id=0,
            eos_token_id=0,
        )
    ).eval()
    judge = Gpt2Judge.__new__(Gpt2Judge)  # skip the Hub download
    judge.device, judge.tok, judge.lm, judge.batch_size = (
        torch.device("cpu"),
        tok,
        lm,
        2,
    )
    tok.bos_token_id = 0
    prompts = ["w5 w6 w7", "w1", "w9 w9 w9 w9 w9"]
    conts = ["w2 w3", "w4 w5 w6 w7", "w8"]
    got = judge(prompts, conts)  # unequal lengths: exercises padding and reordering
    for (nll, n), p, c in zip(got, prompts, conts, strict=True):
        ids = [0] + [int(w[1:]) for w in (p + " " + c).split()]
        n_cont = len(c.split())
        with torch.no_grad():
            logp = lm(torch.tensor([ids])).logits[0].log_softmax(-1)
        ref = -sum(logp[i - 1, ids[i]] for i in range(len(ids) - n_cont, len(ids)))
        assert n == n_cont
        assert abs(nll - float(ref)) < 1e-3
