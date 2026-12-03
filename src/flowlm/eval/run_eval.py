"""Run the quality metrics on a checkpoint or on the untouched base Qwen.

    uv run python -m flowlm.eval.run_eval --base          # runs/base/eval.json
    uv run python -m flowlm.eval.run_eval --ckpt runs/A00 # runs/A00/eval.json
    uv run python -m flowlm.eval.run_eval --ckpt runs/A11/step_500.pt --quick
    uv run python -m flowlm.eval.run_eval --ckpt runs/A00 --metrics m1,m2

``--ckpt`` takes a run dir, ``model.pt`` or ``step_{n}.pt``. Output goes next to
the checkpoint: ``eval.json`` (final), ``eval_step_{n}.json`` (intermediate);
``--quick`` (64 prompts, N = 16, no M4) adds a ``_quick`` suffix so it never
overwrites a full eval. Re-running with a ``--metrics`` subset merges into an
existing file. The ablation runner calls ``evaluate_run``.

Schema: ``meta``, ``m1`` (flow only), ``m2``, ``m3``, ``m4``; see each module.
"""

import argparse
import gc
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from flowlm.device import resolve_device
from flowlm.eval import canvas_acc, denoise, genppl, probes, prompts
from flowlm.models.base import DEFAULT_MODEL, load_text_model
from flowlm.models.checkpoint import load_checkpoint
from flowlm.models.decode import decode_vocab
from flowlm.models.flow_lm import FlowLM

ALL_METRICS = ("m1", "m2", "m3", "m4")
QUICK_PROMPTS = 64
QUICK_STEPS = (16,)


def eval_path(ckpt: Path, quick: bool = False) -> Path:
    """Where the eval of ``ckpt`` (run dir, model.pt or step_{n}.pt) is written."""
    ckpt = Path(ckpt)
    step = re.fullmatch(r"step_(\d+)\.pt", ckpt.name)
    name = f"eval_step_{step[1]}" if step else "eval"
    parent = ckpt.parent if ckpt.suffix == ".pt" else ckpt
    return parent / (name + ("_quick" if quick else "") + ".json")


class _Timer(dict):
    def __call__(self, name: str, fn: Callable):
        t0 = time.perf_counter()
        result = fn()
        self[name] = time.perf_counter() - t0
        return result


def _free(device: torch.device) -> None:
    gc.collect()
    if device.type != "cpu":
        torch.accelerator.empty_cache()


def _model_stage(
    model, tok, metrics, quick, cache_dir, stream_loader, glue_loader, seed, timed
) -> dict:
    """Everything that needs the model: M1, M2, M3 samples, M4 features."""
    flow = isinstance(model, FlowLM)
    n = {"n": QUICK_PROMPTS} if quick else {}
    m2_steps = QUICK_STEPS if quick else canvas_acc.M2_STEPS
    m3_steps = QUICK_STEPS if quick else genppl.M3_STEPS
    eos = tok.eos_token_id if isinstance(tok.eos_token_id, int) else None
    vocab = decode_vocab(tok)
    stream = prompts.eval_stream(tok, cache_dir, loader=stream_loader)
    stage: dict = {
        "out": {},
        "m3_prompts": prompts.m3_prompts(stream, eos, cache_dir, **n),
    }
    out = stage["out"]
    if "m1" in metrics and flow:
        out["m1"] = timed(
            "m1", lambda: denoise.evaluate_m1(model, tok, stream, seed=seed)
        )
    if "m2" in metrics:
        p2 = prompts.m2_prompts(stream, eos, cache_dir, **n)
        out["m2"] = timed(
            "m2", lambda: canvas_acc.evaluate_m2(model, p2, vocab, m2_steps, seed)
        )
    if "m3" in metrics:
        stage["samples"] = timed(
            "m3_generate",
            lambda: genppl.generate_samples(
                model, stage["m3_prompts"], m3_steps, vocab, seed
            ),
        )
    if "m4" in metrics and not quick:
        cache = None if flow else cache_dir  # base features never change
        stage["feats"] = timed(
            "m4_features", lambda: probes.extract_m4(model, tok, glue_loader, cache)
        )
    stage["flow"] = flow
    return stage


def evaluate(
    load: Callable[[], tuple[object, PreTrainedTokenizerBase]],
    metrics: tuple[str, ...] = ALL_METRICS,
    quick: bool = False,
    cache_dir: Path = prompts.CACHE_DIR,
    stream_loader=None,
    glue_loader: Callable[[str], probes.GlueTask] = probes.load_glue,
    judge_factory: Callable[[], genppl.Judge] | None = None,
    device: str | torch.device | None = None,
    seed: int = 0,
) -> dict:
    """Metrics for the model ``load()`` returns, freed before the judge loads.

    ``stream_loader``, ``glue_loader`` and ``judge_factory`` default to OWT shard
    79, ``nyu-mll/glue`` and GPT-2 Large; tests inject small stand-ins.
    """
    timed = _Timer()
    dev = resolve_device(device)
    model, tok = load()
    stage = _model_stage(
        model, tok, metrics, quick, cache_dir, stream_loader, glue_loader, seed, timed
    )
    del model  # the generator must be gone before the judge is loaded
    _free(dev)
    out = stage["out"]
    if "samples" in stage:
        judge = (judge_factory or (lambda: genppl.Gpt2Judge(dev)))()
        out["m3"] = timed(
            "m3_score",
            lambda: genppl.evaluate_m3(
                stage["samples"], stage["m3_prompts"], tok, judge
            ),
        )
        del judge
        _free(dev)
    if "feats" in stage:
        out["m4"] = timed("m4_fit", lambda: probes.fit_m4(stage["feats"], dev))
    meta = {"kind": "flow" if stage["flow"] else "base", "quick": quick, "seed": seed}
    return {"meta": {**meta, "seconds": dict(timed)}, **out}


def evaluate_checkpoint(
    ckpt: str | Path,
    quick: bool = False,
    metrics: tuple[str, ...] = ALL_METRICS,
    out_path: Path | None = None,
    **kwargs,
) -> dict:
    """Evaluate a run dir, ``model.pt`` or ``step_{n}.pt``; write the JSON."""
    ckpt = Path(ckpt)
    holder: dict = {}

    def load():
        model, tok, cfg = load_checkpoint(ckpt, kwargs.get("device"))
        holder["cfg"] = cfg
        return model, tok

    result = evaluate(load, metrics, quick, **kwargs)
    step = re.fullmatch(r"step_(\d+)\.pt", ckpt.name)
    result["meta"].update(
        ckpt=str(ckpt),
        config=holder["cfg"],
        step=int(step[1]) if step else holder["cfg"].get("steps"),
    )
    return _write(result, out_path or eval_path(ckpt, quick))


def evaluate_base(
    runs_dir: str | Path = "runs",
    quick: bool = False,
    metrics: tuple[str, ...] = ALL_METRICS,
    dtype: str = "float32",
    device: str | None = None,
    model: str = DEFAULT_MODEL,
    **kwargs,
) -> dict:
    """Evaluate the untouched Qwen into ``<runs_dir>/base/eval.json``."""
    result = evaluate(
        lambda: load_text_model(model, device, getattr(torch, dtype)),
        metrics,
        quick,
        device=device,
        **kwargs,
    )
    result["meta"].update(model=model, dtype=dtype)
    return _write(result, eval_path(Path(runs_dir) / "base", quick))


RUNNER_METRICS = ("m1", "m2", "m3")  # M4 probes run after the grid


def evaluate_run(run_dir: Path, quick: bool = False) -> dict:
    """Eval of ``<run_dir>/model.pt`` to ``<run_dir>/eval.json`` (runner hook)."""
    return evaluate_checkpoint(Path(run_dir), quick=quick, metrics=RUNNER_METRICS)


def _write(result: dict, path: Path) -> dict:
    """Write ``result`` to ``path``, merging into an existing file's other metrics."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        old_meta = old.pop("meta", {})
        result = {**old, **result, "meta": {**old_meta, **result["meta"]}}
        result["meta"]["seconds"] = {
            **old_meta.get("seconds", {}),
            **result["meta"].get("seconds", {}),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="run dir, model.pt or step_{n}.pt")
    src.add_argument("--base", action="store_true", help="untouched Qwen")
    p.add_argument("--metrics", default=",".join(ALL_METRICS))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--model", default=DEFAULT_MODEL, help="base model only")
    p.add_argument("--dtype", default="float32", help="base model only")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    metrics = tuple(m for m in a.metrics.split(",") if m)
    cache = Path(a.runs_dir) / "eval_cache"
    if a.base:
        evaluate_base(
            a.runs_dir,
            a.quick,
            metrics,
            a.dtype,
            a.device,
            a.model,
            cache_dir=cache,
        )
    else:
        evaluate_checkpoint(a.ckpt, a.quick, metrics, device=a.device, cache_dir=cache)


if __name__ == "__main__":
    main()
