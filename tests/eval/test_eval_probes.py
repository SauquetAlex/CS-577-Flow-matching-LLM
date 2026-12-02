import torch

from flowlm.eval.canvas_acc import device_of
from flowlm.eval.probes import (
    GlueTask,
    accuracy,
    extract_features,
    extract_m4,
    fit_logreg,
    fit_m4,
    run_probe,
    tokenize,
)


def separable(n, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 3, (n,), generator=g)
    centers = 4 * torch.randn(3, d, generator=torch.Generator().manual_seed(123))
    return centers[y] + 0.3 * torch.randn(n, d, generator=g), y


def test_logreg_fits_separable_data():
    x, y = separable(300)
    w = fit_logreg(x, y, l2=1e-4, seed=0)
    assert w.shape == (9, 3)
    assert accuracy(w, x, y) > 0.98


def test_run_probe_on_separable_toy_and_chance_on_noise():
    x, y = separable(400)
    xd, yd = separable(100, seed=1)
    res = run_probe(x, y, xd, yd)
    assert res["acc"] > 0.95 and res["min"] <= res["acc"] <= res["max"]
    assert len(res["accs"]) == 3 and set(res["l2"]) <= {1e-4, 1e-3, 1e-2}
    noise = torch.randn(400, 8, generator=torch.Generator().manual_seed(5))
    res = run_probe(noise, y, noise[:100] + 1, yd)
    assert res["acc"] < 0.6  # labels are independent of the features


def test_stronger_l2_shrinks_weights():
    x, y = separable(200)
    small = fit_logreg(x, y, 1e-4, 0)[:-1].norm()
    big = fit_logreg(x, y, 1e-1, 0)[:-1].norm()
    assert big < small


def ids_of_lengths(lengths, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 64, (n,), generator=g).tolist() for n in lengths]


def test_flow_features_are_batching_invariant(flow):
    ids = ids_of_lengths([3, 7, 3, 9, 7, 3, 5])
    a = extract_features(flow, ids, batch_tokens=10_000)
    b = extract_features(flow, ids, batch_tokens=7)  # forces small batches
    assert a["mean"].shape == (7, 64) and a["last"].shape == (7, 64)
    for pool in a:
        assert torch.allclose(a[pool], b[pool], atol=1e-4)
    # Order is preserved: single-example run matches.
    one = extract_features(flow, [ids[3]])
    assert torch.allclose(one["mean"][0], a["mean"][3], atol=1e-4)


def test_flow_features_use_clean_context_run(flow):
    ids = ids_of_lengths([6])
    x = torch.tensor(ids, device=device_of(flow))
    with torch.no_grad():
        hidden = flow._run(flow.embed(x), 6 % flow.k, None, False)[0].cpu()
    got = extract_features(flow, ids)
    assert torch.allclose(got["mean"][0], hidden.mean(0), atol=1e-5)
    assert torch.allclose(got["last"][0], hidden[-1], atol=1e-5)


def test_base_features(tiny_base):
    ids = ids_of_lengths([4, 6, 4])
    got = extract_features(tiny_base, ids)
    with torch.no_grad():
        x = torch.tensor(ids[1:2], device=device_of(tiny_base))
        ref = tiny_base.model(input_ids=x).last_hidden_state[0].cpu()
    assert torch.allclose(got["last"][1], ref[-1], atol=1e-5)


def test_tokenize_truncates_and_never_returns_empty(tok):
    out = tokenize(tok, ["w1 w2 w3 w4", ""], max_len=2)
    assert out == [[1, 2], [0]]


def toy_glue(task):
    texts = [f"w{i % 5 + 1} w{i % 5 + 2} w3" for i in range(40)]
    y = torch.tensor([i % 2 for i in range(40)])
    return GlueTask(texts, y, texts[:10], y[:10])


def test_extract_and_fit_m4_with_injected_loader_and_base_cache(
    tiny_base, tok, tmp_path
):
    feats = extract_m4(tiny_base, tok, toy_glue, cache_dir=tmp_path)
    assert set(feats) == {"sst2", "mnli_m"}
    assert len(list(tmp_path.glob("probe_feats_base_*"))) == 2
    # Second call must come from the cache, not the model.
    cached = extract_m4(None, tok, toy_glue, cache_dir=tmp_path)
    assert torch.equal(cached["sst2"]["train"]["mean"], feats["sst2"]["train"]["mean"])
    res = fit_m4(feats)
    assert res["sst2"]["best"] in ("mean", "last")
    assert 0 <= res["mnli_m"]["acc"] <= 1
