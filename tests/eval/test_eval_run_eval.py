import json
from pathlib import Path

import pytest
import torch

from flowlm.eval import run_eval
from flowlm.eval.probes import GlueTask


def judge():
    return lambda p, c: [(2.0 * len(x.split()), len(x.split())) for x in c]


def glue(task):
    texts = [f"w{i % 5 + 1} w{i % 5 + 2} w3" for i in range(40)]
    y = torch.tensor([i % 2 for i in range(40)])
    return GlueTask(texts, y, texts[:10], y[:10])


@pytest.fixture
def common(tok, docs, tiny_sizes, tmp_path):
    return {
        "cache_dir": tmp_path / "cache",
        "stream_loader": lambda: docs,
        "glue_loader": glue,
        "judge_factory": judge,
    }


def test_eval_path_naming():
    assert run_eval.eval_path(Path("runs/A")) == Path("runs/A/eval.json")
    assert run_eval.eval_path(Path("runs/A/model.pt")) == Path("runs/A/eval.json")
    assert run_eval.eval_path(Path("runs/A/step_250.pt"), True) == Path(
        "runs/A/eval_step_250_quick.json"
    )


def test_full_flow_eval(flow, tok, common):
    res = run_eval.evaluate(lambda: (flow, tok), **common)
    assert res["meta"]["kind"] == "flow"
    assert {"m1", "m2", "m3", "m4"} <= set(res)
    assert set(res["m2"]) == {"N1", "N4", "N16"}
    assert set(res["m3"]) == {"human", "N4", "N16"}
    assert set(res["m4"]) == {"sst2", "mnli_m"}
    assert res["m1"]["per_t"][0]["t"] == 0.0
    json.dumps(res)


def test_quick_flow_eval_skips_m4_and_uses_n16_only(flow, tok, common):
    res = run_eval.evaluate(lambda: (flow, tok), quick=True, **common)
    assert "m4" not in res
    assert set(res["m2"]) == {"N16"} and set(res["m3"]) == {"human", "N16"}


def test_base_eval_has_no_m1(tiny_base, tok, common):
    res = run_eval.evaluate(lambda: (tiny_base, tok), **common)
    assert res["meta"]["kind"] == "base" and "m1" not in res
    assert set(res["m2"]) == {"ancestral", "greedy"}
    assert set(res["m3"]) == {"human", "ancestral", "greedy"}
    assert set(res["m4"]) == {"sst2", "mnli_m"}


def test_metric_subset_and_deterministic(flow, tok, common):
    a = run_eval.evaluate(lambda: (flow, tok), metrics=("m2",), quick=True, **common)
    b = run_eval.evaluate(lambda: (flow, tok), metrics=("m2",), quick=True, **common)
    assert set(a) == {"meta", "m2"}
    assert a["m2"] == b["m2"]


def test_write_merges_metric_subsets(tmp_path):
    path = tmp_path / "eval.json"
    run_eval._write({"meta": {"seconds": {"m1": 1.0}}, "m1": {"x": 1}}, path)
    out = run_eval._write({"meta": {"seconds": {"m2": 2.0}}, "m2": {"y": 2}}, path)
    assert out["m1"] == {"x": 1} and out["m2"] == {"y": 2}
    assert out["meta"]["seconds"] == {"m1": 1.0, "m2": 2.0}
    assert json.loads(path.read_text()) == out


def test_evaluate_checkpoint_writes_eval_json(flow, tok, common, tmp_path, monkeypatch):
    cfg = {"steps": 100, "k": 4}
    monkeypatch.setattr(run_eval, "load_checkpoint", lambda p, d=None: (flow, tok, cfg))
    run = tmp_path / "runs" / "A00"
    run.mkdir(parents=True)
    res = run_eval.evaluate_checkpoint(run, quick=True, metrics=("m2",), **common)
    path = run / "eval_quick.json"
    assert json.loads(path.read_text())["meta"]["step"] == 100 and "m2" in res
    run_eval.evaluate_checkpoint(
        run / "step_50.pt", quick=True, metrics=("m2",), **common
    )
    assert (run / "eval_step_50_quick.json").exists()
