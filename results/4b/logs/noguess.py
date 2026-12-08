from pathlib import Path

from flowlm.eval.run_eval import _write, evaluate
from flowlm.models.checkpoint import load_checkpoint


def load():
    model, tok, _ = load_checkpoint("runs/4b_sc/step_20000.pt")
    model.self_cond = None  # generation now ignores the previous guess
    return model, tok


result = evaluate(load, ("m2", "m3"), cache_dir=Path("runs/4b/eval_cache"))
_write(result, Path("runs/4b_sc/eval_noguess.json"))
for n, r in result["m2"].items():
    print(
        "M2",
        n,
        round(100 * r["acc"]["mean"], 1),
        [round(100 * x) for x in r["per_position"]["mean"]],
    )
for n, r in result["m3"].items():
    print(
        "M3",
        n,
        "ppl",
        round(r["ppl"]["mean"], 1),
        "entropy",
        round(r["entropy"]["mean"], 2),
    )
