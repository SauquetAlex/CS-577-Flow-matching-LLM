"""Collect every ``runs/*/eval.json`` into the report tables and figures.

    uv run python -m flowlm.eval.aggregate [--runs-dir runs] [--n 16] \
        [--select-best A00,A10,A01,A11]

Writes ``summary.csv``, ``summary.md`` and ``figs/*.pdf`` under the runs dir.
Rows: base Qwen (ancestral T = 1 and greedy), then each run. Tables show
``mean ± CI half-width``; the best value per column is bold, except M3 PPL
(collapsed samples score low). ``select_best`` implements the selection rule:
lowest M3 PPL among runs whose unigram entropy is within 5% of the human reference.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from flowlm.eval.stats import half_width

ORDER = ["base", "A00", "A10", "A01", "A11", "N4", "N16", "TU", "TN", "TW", "R0"]
COLUMNS = [
    ("ppl", "M3 PPL", None),  # not ranked: repetitive samples score low PPL
    ("entropy", "entropy", None),
    ("m2_acc", "M2 acc", True),
    ("sst2", "SST-2", True),
    ("mnli_m", "MNLI-m", True),
    ("m1_acc", "M1 acc @ t*", True),
]


def load_evals(runs_dir: Path) -> dict[str, dict]:
    """``{run id: eval.json}`` in plan order (base first), unknown ids sorted after."""
    found = {
        d.name: json.loads((d / "eval.json").read_text())
        for d in Path(runs_dir).iterdir()
        if (d / "eval.json").exists()
    }
    rank = {name: i for i, name in enumerate(ORDER)}
    return dict(
        sorted(found.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0]))
    )


def _ci(d: dict | None) -> tuple[float | None, float | None]:
    return (None, None) if d is None else (d["mean"], half_width(d))


def rows_for(run_id: str, ev: dict, n: int = 16) -> list[dict]:
    """Table rows for one eval: one per sampler (flow: ``N<n>``; base: ancestral,
    greedy, plus a ``human`` row for the true continuations)."""
    modes = ["human", "ancestral", "greedy"] if run_id == "base" else [f"N{n}"]
    rows = []
    for mode in modes:
        m3 = ev.get("m3", {}).get(mode)
        m2 = ev.get("m2", {}).get(mode)
        m4 = ev.get("m4", {}) if mode != "human" else {}
        eq = (ev.get("m1") or {}).get("equal_info")
        human = ev.get("m3", {}).get("human")
        name = "human" if mode == "human" else f"base ({mode})"
        row = {"run": run_id if run_id != "base" else name, "mode": mode}
        for key, d in (
            ("ppl", m3 and m3["ppl"]),
            ("entropy", m3 and m3["entropy"]),
            ("distinct2", m3 and m3["distinct2"]),
            ("distinct3", m3 and m3["distinct3"]),
            ("top_share", m3 and m3["top_share"]),
            ("m2_acc", m2 and m2["acc"]),
            ("m1_acc", eq and eq["acc"]),
        ):
            row[key], row[key + "_hw"] = _ci(d)
        row["tok_s"] = m3["tok_s"] if m3 else None
        row["human_entropy"] = human["entropy"]["mean"] if human else None
        row["t_star"] = eq["t"] if eq else None
        for task in ("sst2", "mnli_m"):
            t = m4.get(task)
            row[task] = t["acc"] if t else None
            row[task + "_range"] = (
                t[t["best"]]["max"] - t[t["best"]]["min"] if t else None
            )
        rows.append(row)
    return rows


def select_best(rows: list[dict], ids: list[str], tol: float = 0.05) -> str | None:
    """Lowest M3 PPL among ``ids`` whose entropy is within ``tol`` of the human's."""
    ok = [
        r
        for r in rows
        if r["run"] in ids
        and r["ppl"] is not None
        and r["human_entropy"]
        and abs(r["entropy"] - r["human_entropy"]) <= tol * r["human_entropy"]
    ]
    return min(ok, key=lambda r: r["ppl"])["run"] if ok else None


def _fmt(row: dict, key: str, bold: bool) -> str:
    v = row.get(key)
    if v is None:
        return "-"
    if key in ("sst2", "mnli_m"):
        s = f"{100 * v:.1f}"
        if row.get(key + "_range") is not None:
            s += f" (±{50 * row[key + '_range']:.1f})"
    else:
        hw = row.get(key + "_hw")
        scale = 100 if key in ("m2_acc", "m1_acc") else 1
        s = f"{scale * v:.2f}" + (f" ± {scale * hw:.2f}" if hw is not None else "")
    return f"**{s}**" if bold else s


def to_markdown(rows: list[dict], n: int, best: str | None = None) -> str:
    best_val = {}
    for key, _, higher in COLUMNS:
        if higher is None:
            continue
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            best_val[key] = max(vals) if higher else min(vals)
    head = ["run", *(label for _, label, _ in COLUMNS), "tok/s"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["run"]]
        for key, _, _ in COLUMNS:
            is_best = key in best_val and r.get(key) == best_val[key]
            cells.append(_fmt(r, key, is_best))
        cells.append("-" if r["tok_s"] is None else f"{r['tok_s']:.0f}")
        lines.append("| " + " | ".join(cells) + " |")
    text = (
        f"Flow rows use N = {n} Euler steps. M3 PPL: GPT-2 Large judge; not bolded, "
        "since repetitive samples score low PPL, so read it with entropy (real "
        "text: see the human row). M2/M1/SST-2/MNLI-m in %. M4 shows the median "
        "over 3 probe seeds "
        "(± half the range). M1 acc is at t*, where decoding the noisy input is "
        "50% accurate.\n\n"
    )
    text += "\n".join(lines) + "\n"
    if best:
        text += f"\nSelected arch (lowest PPL, entropy within 5% of human): {best}\n"
    return text


def write_tables(rows: list[dict], out: Path, n: int, best: str | None) -> None:
    keys = list(rows[0]) if rows else []
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.md").write_text(to_markdown(rows, n, best), encoding="utf-8")


def _steps(runs_dir: Path, run_id: str) -> list[tuple[int, dict]]:
    """``(step, eval)`` from this run's ``eval_step_*`` files and its final eval."""
    out = []
    for f in (Path(runs_dir) / run_id).glob("eval_step_*.json"):
        m = re.fullmatch(r"eval_step_(\d+)(_quick)?\.json", f.name)
        if m:
            out.append((int(m[1]), json.loads(f.read_text())))
    final = Path(runs_dir) / run_id / "eval.json"
    if final.exists():
        ev = json.loads(final.read_text())
        step = ev["meta"].get("step")
        if step:
            out.append((int(step), ev))
    return sorted(out, key=lambda x: x[0])


def _band(ax, x, ci: dict, **kw):
    (line,) = ax.plot(x, ci["mean"], **kw)
    ax.fill_between(x, ci["lo"], ci["hi"], color=line.get_color(), alpha=0.15, lw=0)


def make_figures(evals: dict[str, dict], runs_dir: Path, out: Path, n: int) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    base = evals.get("base", {})
    flow = {k: v for k, v in evals.items() if k != "base"}

    def base_lines(ax, getter, label=True):
        for mode, style in (("ancestral", "--"), ("greedy", ":")):
            v = getter(base, mode)
            if v is not None:
                ax.axhline(
                    v,
                    color="k",
                    ls=style,
                    lw=1,
                    label=f"base {mode}" if label else None,
                )

    # M3 PPL vs Euler steps
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for run, ev in flow.items():
        m3 = {
            int(k[1:]): v
            for k, v in ev.get("m3", {}).items()
            if re.fullmatch(r"N\d+", k)
        }
        if m3:
            ns = sorted(m3)
            ax.errorbar(
                ns,
                [m3[i]["ppl"]["mean"] for i in ns],
                [
                    [m3[i]["ppl"]["mean"] - m3[i]["ppl"]["lo"] for i in ns],
                    [m3[i]["ppl"]["hi"] - m3[i]["ppl"]["mean"] for i in ns],
                ],
                marker="o",
                ms=3,
                capsize=2,
                label=run,
            )
    base_lines(ax, lambda b, m: b.get("m3", {}).get(m, {}).get("ppl", {}).get("mean"))
    human = next(
        (
            e["m3"]["human"]["ppl"]["mean"]
            for e in evals.values()
            if "human" in e.get("m3", {})
        ),
        None,
    )
    if human is not None:
        ax.axhline(human, color="gray", ls="-.", lw=1, label="human")
    ax.set(xscale="log", yscale="log", xlabel="Euler steps N", ylabel="GPT-2 Large PPL")
    ax.set_xticks([4, 16, 64], ["4", "16", "64"])
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "ppl_vs_steps.pdf")
    plt.close(fig)

    # M2 per-position accuracy
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for run, ev in flow.items():
        m2 = ev.get("m2", {}).get(f"N{n}")
        if m2:
            pos = np.arange(1, len(m2["per_position"]["mean"]) + 1)
            _band(ax, pos, m2["per_position"], label=run)
    for mode, style in (("ancestral", "--"), ("greedy", ":")):
        m2 = base.get("m2", {}).get(mode)
        if m2:
            pos = np.arange(1, len(m2["per_position"]["mean"]) + 1)
            ax.plot(
                pos, m2["per_position"]["mean"], "k" + style, lw=1, label=f"base {mode}"
            )
    ax.set(xlabel="canvas position", ylabel="exact-match accuracy")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "m2_per_position.pdf")
    plt.close(fig)

    # M1 loss ratio and accuracy gain over the input vs t
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for run, ev in flow.items():
        per_t = (ev.get("m1") or {}).get("per_t")
        if per_t:
            ts = [e["t"] for e in per_t]
            axes[0].plot(
                ts,
                [e["loss_ratio"]["mean"] for e in per_t],
                marker="o",
                ms=3,
                label=run,
            )
            sel = [e for e in per_t if e["input_acc"] is not None]
            axes[1].plot(
                [e["t"] for e in sel],
                [e["acc"]["mean"] - e["input_acc"]["mean"] for e in sel],
                marker="o",
                ms=3,
                label=run,
            )
    axes[0].set(xlabel="t", ylabel="loss / zero-predictor loss")
    axes[1].set(xlabel="t", ylabel="acc - input acc")
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "m1_denoise.pdf")
    plt.close(fig)

    # Quality vs training step (runs with intermediate evals), base as lines
    curves = {r: s for r in flow if len(s := _steps(runs_dir, r)) > 1}
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        for run, series in curves.items():
            key = f"N{n}"
            pts = [
                (s, e)
                for s, e in series
                if key in e.get("m3", {}) and key in e.get("m2", {})
            ]
            if not pts:
                continue
            xs = [s for s, _ in pts]
            axes[0].plot(
                xs, [e["m2"][key]["acc"]["mean"] for _, e in pts], marker="o", label=run
            )
            axes[1].plot(
                xs, [e["m3"][key]["ppl"]["mean"] for _, e in pts], marker="o", label=run
            )
        base_lines(
            axes[0], lambda b, m: b.get("m2", {}).get(m, {}).get("acc", {}).get("mean")
        )
        base_lines(
            axes[1],
            lambda b, m: b.get("m3", {}).get(m, {}).get("ppl", {}).get("mean"),
            False,
        )
        axes[0].set(xlabel="training step", ylabel=f"M2 acc (N={n})")
        axes[1].set(xlabel="training step", ylabel=f"M3 PPL (N={n})", yscale="log")
        axes[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "curve_vs_step.pdf")
        plt.close(fig)

    # Held-out accuracy at t = 0.5 vs step, from the training logs
    fig, ax = plt.subplots(figsize=(5, 3.5))
    plotted = False
    for run in flow:
        log = Path(runs_dir) / run / "train.jsonl"
        if not log.exists():
            continue
        pts = []
        for line in log.read_text().splitlines():
            rec = json.loads(line)
            at = [e for e in rec.get("per_t", []) if abs(e["t"] - 0.5) < 1e-6]
            if at:
                pts.append((rec["step"], at[0]["acc"]))
        if pts:
            ax.plot(*zip(*pts, strict=True), label=run)
            plotted = True
    if plotted:
        ax.set(xlabel="training step", ylabel="held-out acc at t = 0.5")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "acc_vs_step.pdf")
    plt.close(fig)
    loss_curves(list(flow), Path(runs_dir), out)


def _ema(xs: list[float], alpha: float = 0.2) -> list[float]:
    out, m = [], xs[0]
    for x in xs:
        m = alpha * x + (1 - alpha) * m
        out.append(m)
    return out


def loss_curves(runs: list[str], runs_dir: Path, out: Path) -> None:
    """Training loss (one batch per point, EMA-smoothed) and held-out loss ratio
    at t = 0.5 and 0.9 vs step. Raw losses depend on the noise scale and t
    distribution, so compare those runs on the held-out panels."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    logs = {}
    for run in runs:
        log = runs_dir / run / "train.jsonl"
        if log.exists():
            logs[run] = [json.loads(x) for x in log.read_text().splitlines() if x]
    if not logs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for run, recs in logs.items():
        steps = [r["step"] for r in recs]
        axes[0].plot(steps, _ema([r["loss"] for r in recs]), label=run)
        for ax, t in zip(axes[1:], (0.5, 0.9), strict=True):
            pts = [
                (r["step"], e["loss_ratio"])
                for r in recs
                for e in r.get("per_t", [])
                if abs(e["t"] - t) < 1e-6
            ]
            if pts:
                ax.plot(*zip(*pts, strict=True), label=run)
    axes[0].set(xlabel="training step", ylabel="train loss (EMA)", yscale="log")
    for ax, t in zip(axes[1:], (0.5, 0.9), strict=True):
        ax.set(xlabel="training step", ylabel=f"held-out loss ratio at t = {t}")
    axes[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "loss_vs_step.pdf")
    plt.close(fig)


def aggregate(
    runs_dir: str | Path = "runs", n: int = 16, arch: list[str] | None = None
) -> str | None:
    """Write the tables and figures; return the selected arch if ``arch`` is given."""
    runs_dir = Path(runs_dir)
    evals = load_evals(runs_dir)
    rows = [r for run, ev in evals.items() for r in rows_for(run, ev, n)]
    best = select_best(rows, arch) if arch else None
    (runs_dir / "figs").mkdir(parents=True, exist_ok=True)
    write_tables(rows, runs_dir, n, best)
    make_figures(evals, runs_dir, runs_dir / "figs", n)
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--n", type=int, default=16, help="Euler steps for the table")
    p.add_argument("--select-best", default="", help="comma-separated arch run ids")
    a = p.parse_args()
    arch = [x for x in a.select_best.split(",") if x]
    best = aggregate(a.runs_dir, a.n, arch or None)
    if arch:
        print(f"best arch: {best}")


if __name__ == "__main__":
    main()
