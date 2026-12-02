import json

from flowlm.eval import aggregate


def ci(mean, hw=0.1):
    return {"mean": mean, "lo": mean - hw, "hi": mean + hw}


def m3(ppl, entropy):
    return {
        "ppl": ci(ppl, 1),
        "entropy": ci(entropy, 0.05),
        "distinct2": ci(0.9),
        "distinct3": ci(0.95),
        "top_share": ci(0.1),
        "tok_s": 100.0,
    }


def m2(acc):
    return {"acc": ci(acc), "per_position": {k: [v] * 4 for k, v in ci(acc).items()}}


def flow_eval(ppl, entropy, acc, step=None):
    return {
        "meta": {"kind": "flow", "step": step},
        "m1": {
            "per_t": [
                {"t": 0.0, "loss_ratio": ci(1), "acc": ci(0.1), "input_acc": None},
                {"t": 0.5, "loss_ratio": ci(0.5), "acc": ci(0.6), "input_acc": ci(0.5)},
            ],
            "equal_info": {"t": 0.5, "acc": ci(0.6)},
        },
        "m2": {"N16": m2(acc), "N4": m2(acc / 2)},
        "m3": {
            "human": m3(20, 4.0),
            "N16": m3(ppl, entropy),
            "N4": m3(ppl * 2, entropy),
        },
        "m4": {
            "sst2": {"best": "mean", "acc": 0.8, "mean": {"min": 0.79, "max": 0.81}},
            "mnli_m": {"best": "mean", "acc": 0.6, "mean": {"min": 0.58, "max": 0.62}},
        },
    }


def write_runs(root):
    base = {
        "meta": {"kind": "base"},
        "m2": {"ancestral": m2(0.3), "greedy": m2(0.4)},
        "m3": {"human": m3(20, 4.0), "ancestral": m3(25, 4.0), "greedy": m3(5, 2.0)},
        "m4": flow_eval(0, 0, 0)["m4"],
    }
    runs = {
        "base": base,
        "A00": flow_eval(30, 3.9, 0.2),
        "A10": flow_eval(10, 2.5, 0.3),  # low PPL but collapsed entropy
        "A01": flow_eval(40, 3.95, 0.1),
    }
    for name, ev in runs.items():
        (root / name).mkdir()
        (root / name / "eval.json").write_text(json.dumps(ev))
    (root / "A00" / "eval_step_50_quick.json").write_text(
        json.dumps(flow_eval(60, 3.9, 0.1, 50))
    )
    (root / "A00" / "eval.json").write_text(json.dumps(flow_eval(30, 3.9, 0.2, 100)))


def test_rows_and_selection_rule(tmp_path):
    write_runs(tmp_path)
    evals = aggregate.load_evals(tmp_path)
    assert list(evals) == ["base", "A00", "A10", "A01"]
    rows = [r for run, ev in evals.items() for r in aggregate.rows_for(run, ev)]
    assert [r["run"] for r in rows][:4] == [
        "human",
        "base (ancestral)",
        "base (greedy)",
        "A00",
    ]
    # A10 has the lowest PPL but its entropy is 37% below human: excluded.
    assert aggregate.select_best(rows, ["A00", "A10", "A01"]) == "A00"
    assert aggregate.select_best(rows, ["A10"]) is None


def test_markdown_bolds_best_and_formats_ci(tmp_path):
    write_runs(tmp_path)
    evals = aggregate.load_evals(tmp_path)
    rows = [r for run, ev in evals.items() for r in aggregate.rows_for(run, ev)]
    md = aggregate.to_markdown(rows, 16, "A00")
    assert "**5.00 ± 1.00**" not in md  # PPL is never bolded (collapse scores low)
    assert "30.00 ± 1.00" in md and "(±" in md
    assert "Selected arch" in md


def test_aggregate_writes_all_outputs(tmp_path):
    write_runs(tmp_path)
    best = aggregate.aggregate(tmp_path, 16, ["A00", "A10", "A01"])
    assert best == "A00"
    assert (tmp_path / "summary.csv").read_text().startswith("run,")
    assert "base (greedy)" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    for name in ("ppl_vs_steps", "m2_per_position", "m1_denoise", "curve_vs_step"):
        assert (tmp_path / "figs" / f"{name}.pdf").stat().st_size > 0
