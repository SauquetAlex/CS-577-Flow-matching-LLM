import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(f):
    return [json.loads(line) for line in open(f) if line.strip()]


a, b = load("4b_ce/train.jsonl"), load("4b_sc/train.jsonl")
OFF = 20001
xs = [r["step"] for r in a] + [r["step"] + OFF for r in b]
xb = [r["step"] + OFF for r in b]
fig, (ax, al) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
for i, t in enumerate((0, 0.25, 0.5, 0.75, 0.9)):
    ys = [100 * r["per_t"][i]["acc"] for r in a + b]
    (line,) = ax.plot(xs, ys, label=f"t={t}")
    sc = [100 * r["per_t"][i]["acc_sc"] for r in b]
    ax.plot(xb, sc, ":", color=line.get_color(), lw=2)
    base = a[0]["per_t"][i]["input_acc"]
    if base is not None:
        ax.axhline(100 * base, ls="--", lw=0.8, color=line.get_color(), alpha=0.6)
ax.set(
    ylabel="held-out accuracy (%)",
    ylim=(0, 102),
    title="solid: acc | dotted: with self-conditioning | dashed: matching only"
    " | black line: second run starts",
)
ax.legend()

loss = [r["loss"] for r in a + b]
W = 20
smooth = [
    sum(loss[max(0, i - W) : i + W + 1]) / len(loss[max(0, i - W) : i + W + 1])
    for i in range(len(loss))
]
al.plot(xs, loss, color="C0", alpha=0.25, label="one batch")
al.plot(xs, smooth, color="C0", lw=2, label="smoothed")
al.set(xlabel="total step", ylabel="training loss (CE)", ylim=(0, None))
al.legend()
for x in (ax, al):
    x.axvline(OFF, color="k", lw=1)
fig.savefig("plot_both.png", dpi=120, bbox_inches="tight")
print("saved plot_both.png, second run up to step", b[-1]["step"])
