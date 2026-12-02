"""Run the ablation grid, one training subprocess per run.

Each run writes ``<runs-dir>/<id>/`` with ``config.json``, ``train.jsonl``,
``stdout.log`` and checkpoints. Markers in that directory:

- ``RUNNING``: exists while the run trains or is evaluated (the GPU is busy).
- ``DONE``: training finished; the run is skipped on the next invocation.
- ``PENDING_EVAL``: the eval hook (``flowlm.eval.run_eval.evaluate_run``) was
  missing or failed; a later invocation retries it.

Settings shared by all runs (steps, batch size, dtype, ...) come from
``<runs-dir>/common.json``, written after the memory and throughput smoke test.

Usage:
    uv run python -m flowlm.tools.ablate --phase arch
    uv run python -m flowlm.tools.ablate --phase noise,tdist,rescale --best A10
"""

import argparse
import json
import os
import subprocess
import sys
import traceback
from dataclasses import asdict, fields
from pathlib import Path

from flowlm.training.train import TrainConfig

# phase: arch | noise | tdist | rescale. bidirectional/deltanet_backward of None
# mean "same as the best arch run". Order is the execution order.
RUNS: list[dict] = [
    {"id": "A00", "phase": "arch", "bidirectional": False, "deltanet_backward": False},
    {"id": "A10", "phase": "arch", "bidirectional": True, "deltanet_backward": False},
    {"id": "A01", "phase": "arch", "bidirectional": False, "deltanet_backward": True},
    {"id": "A11", "phase": "arch", "bidirectional": True, "deltanet_backward": True},
    {"id": "R0", "phase": "rescale", "no_input_rescale": True},
    {"id": "N4", "phase": "noise", "noise_scale": 4.0},
    {"id": "N16", "phase": "noise", "noise_scale": 16.0},
    {"id": "TU", "phase": "tdist", "t_dist": "uniform"},
    {"id": "TN", "phase": "tdist", "t_std": 0.5},
    {"id": "TW", "phase": "tdist", "t_std": 2.0},
]
PHASES = {"arch", "noise", "tdist", "rescale"}
SHARED = ("steps", "tokens_per_batch", "window_len", "dtype")
CONFIG_FIELDS = {f.name for f in fields(TrainConfig)}


def build_config(
    run: dict, common: dict, best: dict | None, runs_dir: Path
) -> TrainConfig:
    """The ``TrainConfig`` for one table row on top of the shared settings."""
    overrides = {k: v for k, v in run.items() if k in CONFIG_FIELDS}
    if run["phase"] != "arch":
        if best is None:
            raise SystemExit(f"{run['id']} needs --best <arch run id>")
        overrides["bidirectional"] = best["bidirectional"]
        overrides["deltanet_backward"] = best["deltanet_backward"]
    unknown = set(common) - CONFIG_FIELDS
    if unknown:
        raise SystemExit(f"unknown keys in common.json: {sorted(unknown)}")
    cfg = {**common, **overrides}
    run_dir = runs_dir / run["id"]
    cfg["out_dir"] = str(run_dir)
    cfg["log_jsonl"] = str(run_dir / "train.jsonl")
    if run["phase"] == "arch" and "steps" in cfg:
        cfg["save_every"] = max(1, cfg["steps"] // 4)  # 25/50/75% (100% is model.pt)
    return TrainConfig(**cfg)


def select_runs(phases: str, ids: str | None) -> list[dict]:
    """Table rows in the given comma-separated phases (or ``all``), in table order."""
    wanted = PHASES if phases == "all" else set(phases.split(","))
    if wanted - PHASES:
        raise SystemExit(f"unknown phase(s): {sorted(wanted - PHASES)}")
    chosen = [r for r in RUNS if r["phase"] in wanted]
    if ids:
        keep = set(ids.split(","))
        chosen = [r for r in chosen if r["id"] in keep]
    return chosen


def command(cfg: TrainConfig) -> list[str]:
    args = [sys.executable, "-u", "-m", "flowlm.training.train"]
    for name, value in asdict(cfg).items():
        if value is None or value is False:
            continue
        flag = "--" + name.replace("_", "-")
        args += [flag] if value is True else [flag, str(value)]
    return args


def train_subprocess(cfg: TrainConfig, run_dir: Path) -> None:
    """Train in a child process (all GPU memory is released when it exits)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with (run_dir / "stdout.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command(cfg),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        if proc.wait() != 0:
            raise RuntimeError(f"training failed with exit code {proc.returncode}")


def run_eval(run_dir: Path) -> None:
    """Call the quality-metric hook, or leave a ``PENDING_EVAL`` marker."""
    pending = run_dir / "PENDING_EVAL"
    try:
        from flowlm.eval.run_eval import evaluate_run
    except ImportError:
        pending.touch()
        return
    try:
        evaluate_run(run_dir, quick=False)
    except Exception:
        traceback.print_exc()
        pending.touch()
        return
    pending.unlink(missing_ok=True)


def execute(run: dict, cfg: TrainConfig, runs_dir: Path) -> None:
    run_dir = runs_dir / run["id"]
    done, pending = run_dir / "DONE", run_dir / "PENDING_EVAL"
    if done.exists() and not pending.exists():
        print(f"{run['id']}: done, skipping")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    running = run_dir / "RUNNING"
    running.touch()
    try:
        if not done.exists():
            print(f"{run['id']}: training", flush=True)
            (run_dir / "train.jsonl").unlink(missing_ok=True)
            (run_dir / "config.json").write_text(
                json.dumps({"id": run["id"], **asdict(cfg)}, indent=2)
            )
            train_subprocess(cfg, run_dir)
            done.touch()
        print(f"{run['id']}: evaluating", flush=True)
        run_eval(run_dir)
    finally:
        running.unlink(missing_ok=True)


def arch_run(run_id: str) -> dict:
    run = next((r for r in RUNS if r["id"] == run_id), None)
    if run is None or run["phase"] != "arch":
        raise SystemExit(f"--best must be one of the arch runs, got {run_id!r}")
    return run


def heldout_acc(run_dir: Path, t: float = 0.5, last: int = 3) -> float | None:
    """Mean held-out accuracy at ``t`` over the last ``last`` log steps."""
    path = run_dir / "train.jsonl"
    if not path.exists():
        return None
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    accs = [p["acc"] for x in lines[-last:] for p in x["per_t"] if p["t"] == t]
    return sum(accs) / len(accs) if accs else None


def auto_best(runs_dir: Path) -> str:
    """The best arch run: ``aggregate.select_best`` (lowest M3 PPL at human-like
    entropy), else the highest held-out accuracy at t = 0.5. Recorded in
    ``best.json``."""
    ids = [r["id"] for r in RUNS if r["phase"] == "arch"]
    best, rule = None, "gen PPL at human-like entropy"
    try:
        from flowlm.eval.aggregate import aggregate

        best = aggregate(runs_dir, 16, ids)
    except Exception:
        traceback.print_exc()
    if best is None:
        rule = "held-out acc at t=0.5, last 3 log steps"
        scores = {i: heldout_acc(runs_dir / i) for i in ids}
        scored = {i: s for i, s in scores.items() if s is not None}
        if not scored:
            raise SystemExit("no arch run has results to pick the best from")
        best = max(scored, key=lambda i: scored[i])
    (runs_dir / "best.json").write_text(json.dumps({"best": best, "rule": rule}))
    print(f"best arch: {best} ({rule})", flush=True)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", help="arch|noise|tdist|rescale|all")
    parser.add_argument("--best", help="best arch run id (e.g. A10), or auto")
    parser.add_argument("--ids", help="only these run ids (comma-separated)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    for name in SHARED:
        parser.add_argument("--" + name.replace("_", "-"), type=str)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    common_path = runs_dir / "common.json"
    common = json.loads(common_path.read_text()) if common_path.exists() else {}
    for name in SHARED:
        value = getattr(args, name)
        if value is not None:
            common[name] = type(getattr(TrainConfig, name))(value)
    best = None
    if args.best and args.best != "auto":
        best = arch_run(args.best)

    for run in select_runs(args.phase, args.ids):
        if best is None and args.best == "auto" and run["phase"] != "arch":
            best = arch_run(auto_best(runs_dir))
        cfg = build_config(run, common, best, runs_dir)
        if args.dry_run:
            print(run["id"], " ".join(command(cfg)))
        else:
            execute(run, cfg, runs_dir)


if __name__ == "__main__":
    main()
