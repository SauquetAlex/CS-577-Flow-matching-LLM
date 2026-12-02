import json

import pytest

from flowlm.tools import ablate


def write_common(runs_dir, **extra):
    runs_dir.mkdir(parents=True, exist_ok=True)
    common = {"steps": 100, "tokens_per_batch": 4096, "window_len": 512, **extra}
    (runs_dir / "common.json").write_text(json.dumps(common))
    return common


def test_select_runs_order_and_phases():
    assert [r["id"] for r in ablate.select_runs("arch", None)] == [
        "A00",
        "A10",
        "A01",
        "A11",
    ]
    ids = [r["id"] for r in ablate.select_runs("noise,tdist,rescale", None)]
    assert ids == ["R0", "N4", "N16", "TU", "TN", "TW"]
    assert len(ablate.select_runs("all", None)) == 10
    assert [r["id"] for r in ablate.select_runs("all", "TN,A00")] == ["A00", "TN"]
    with pytest.raises(SystemExit):
        ablate.select_runs("bogus", None)


def test_build_config(tmp_path):
    common = write_common(tmp_path)
    by_id = {r["id"]: r for r in ablate.RUNS}
    a11 = ablate.build_config(by_id["A11"], common, None, tmp_path)
    assert a11.bidirectional and a11.deltanet_backward and a11.save_every == 25
    assert a11.out_dir == str(tmp_path / "A11")
    assert a11.log_jsonl == str(tmp_path / "A11" / "train.jsonl")
    best = by_id["A10"]
    tw = ablate.build_config(by_id["TW"], common, best, tmp_path)
    assert tw.bidirectional and not tw.deltanet_backward
    assert tw.t_std == 2.0 and tw.t_mean == 0.0 and tw.save_every == 0
    assert ablate.build_config(by_id["R0"], common, best, tmp_path).no_input_rescale
    assert ablate.build_config(by_id["TU"], common, best, tmp_path).t_dist == "uniform"
    assert ablate.build_config(by_id["N16"], common, best, tmp_path).noise_scale == 16.0
    with pytest.raises(SystemExit):
        ablate.build_config(by_id["N4"], common, None, tmp_path)
    with pytest.raises(SystemExit):
        ablate.build_config(by_id["A00"], {"bogus": 1}, None, tmp_path)


def test_command_flags(tmp_path):
    common = write_common(tmp_path, dtype="bfloat16", grad_ckpt=True)
    run = next(r for r in ablate.RUNS if r["id"] == "A11")
    cmd = ablate.command(ablate.build_config(run, common, None, tmp_path))
    assert "--bidirectional" in cmd and "--deltanet-backward" in cmd
    assert "--grad-ckpt" in cmd and "--no-input-rescale" not in cmd
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16"
    assert "--num-docs" not in cmd  # None values are left to the default


def test_execute_markers(tmp_path, monkeypatch):
    common = write_common(tmp_path)
    run = ablate.RUNS[0]
    cfg = ablate.build_config(run, common, None, tmp_path)
    run_dir = tmp_path / "A00"
    seen = {}

    def fake_train(cfg, run_dir):
        seen["running"] = (run_dir / "RUNNING").exists()
        seen["count"] = seen.get("count", 0) + 1

    monkeypatch.setattr(ablate, "train_subprocess", fake_train)
    monkeypatch.setattr(ablate, "run_eval", lambda d: (d / "PENDING_EVAL").touch())
    ablate.execute(run, cfg, tmp_path)
    assert seen["running"] and not (run_dir / "RUNNING").exists()
    assert (run_dir / "DONE").exists() and (run_dir / "PENDING_EVAL").exists()
    assert json.loads((run_dir / "config.json").read_text())["id"] == "A00"

    # DONE + PENDING_EVAL: no retraining, eval is retried and the marker cleared
    monkeypatch.setattr(ablate, "run_eval", lambda d: (d / "PENDING_EVAL").unlink())
    ablate.execute(run, cfg, tmp_path)
    assert seen["count"] == 1 and not (run_dir / "PENDING_EVAL").exists()
    ablate.execute(run, cfg, tmp_path)  # fully done: skipped
    assert seen["count"] == 1


def test_failed_training_clears_running_without_done(tmp_path, monkeypatch):
    common = write_common(tmp_path)
    run = ablate.RUNS[0]
    cfg = ablate.build_config(run, common, None, tmp_path)

    def boom(cfg, run_dir):
        raise RuntimeError("oom")

    monkeypatch.setattr(ablate, "train_subprocess", boom)
    with pytest.raises(RuntimeError):
        ablate.execute(run, cfg, tmp_path)
    assert not (tmp_path / "A00" / "RUNNING").exists()
    assert not (tmp_path / "A00" / "DONE").exists()


def test_run_eval_without_hook_leaves_marker(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "flowlm.eval.run_eval", None)
    ablate.run_eval(tmp_path)
    assert (tmp_path / "PENDING_EVAL").exists()


def test_auto_best_falls_back_to_heldout_acc(tmp_path, monkeypatch):
    import flowlm.eval.aggregate as agg

    monkeypatch.setattr(agg, "aggregate", lambda *a, **k: None)
    for run_id, acc in [("A00", 0.4), ("A10", 0.6), ("A01", 0.5)]:
        d = tmp_path / run_id
        d.mkdir()
        line = {"step": 1, "per_t": [{"t": 0.5, "acc": acc}, {"t": 0.9, "acc": 1.0}]}
        (d / "train.jsonl").write_text(json.dumps(line) + "\n")
    assert ablate.auto_best(tmp_path) == "A10"
    assert json.loads((tmp_path / "best.json").read_text())["best"] == "A10"
