"""Training loop for the flow model (layout A).

Each step samples a batch (``flowlm.data.windows.sample_batch``), computes the
flow loss (``flowlm.training.loss``), and takes an AdamW step on everything
except the frozen embedding E. New parameters (gate, head, time embedding) get
their own learning rate ``new_param_lr``. Diagnostics use a fixed batch from a
held-out shard.

Usage:
    uv run python -m flowlm.training.train --steps 100 --window-len 512 \
        [--bidirectional] [--deltanet-backward]
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from flowlm.data.sources import openwebtext, tokenize_to_stream
from flowlm.data.windows import sample_batch
from flowlm.models.backward_deltanet import BackwardDeltaNet
from flowlm.models.base import DEFAULT_MODEL, load_text_model
from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss
from flowlm.training.metrics import evaluate_at_t, format_eval


@dataclass
class TrainConfig:
    model: str = DEFAULT_MODEL
    device: str | None = None  # None: $FLOWLM_DEVICE or cpu
    dtype: str = "float32"  # or "bfloat16": half the memory, coarser updates
    k: int = 16
    bidirectional: bool = False
    deltanet_backward: bool = False
    window_len: int = 32768  # max prompt + canvases + noisy canvas
    tokens_per_batch: int = 32768
    t_dist: str = "logit_normal"  # or "uniform"
    t_mean: float = 0.0  # logit_normal: t = sigmoid(t_mean + t_std * N(0, 1))
    t_std: float = 1.0
    noise_scale: float = 8.0  # noise std = noise_scale * std(E)
    output: str = "linear"  # or "lm_head": pretrained LM head trained with CE
    self_cond: bool = False  # feed back the previous guess (half of the batches)
    init_from: str = ""  # start from this model.pt's weights (new optimizer)
    no_input_rescale: bool = False  # feed X_t to layer 0 without the c_in rescale
    lr: float = 1e-5
    new_param_lr: float = 1e-4  # gate, head, time_embed, self_cond
    warmup_steps: int = 100  # linear LR warmup from 0
    steps: int = 1000
    log_every: int = 10
    eval_tokens: int = 16384  # size of the fixed diagnostics batch
    eval_shard: int = 79  # held-out OpenWebText shard for diagnostics
    eval_docs: int = 2000
    log_jsonl: str = ""  # append one JSON object per log step
    grad_ckpt: bool = False  # recompute activations in backward
    autocast: bool = False  # bfloat16 autocast (for float32 weights)
    check_updates: bool = False  # report the fraction of params changed at the end
    save_every: int = 0  # step_{n}.pt (bf16, trainable only); 0: final model.pt only
    resume_every: int = 0  # overwrite resume.pt (full training state); 0: never
    resume: bool = False  # continue from out_dir/resume.pt if it exists
    no_save: bool = False  # skip checkpoints (e.g. smoke tests)
    out_dir: str = "checkpoints/run"
    shard: int = 0
    num_docs: int | None = None  # None: whole shard
    seed: int = 0


def is_new_param(name: str) -> bool:
    return name.startswith(("head.", "time_embed.", "self_cond.")) or name.endswith(
        ".gate"
    )


def gate_stats(model: FlowLM) -> tuple[float | None, float | None]:
    """Mean and max |gate| over all BackwardDeltaNet layers (None without any)."""
    gates = [
        m.gate.detach().abs().float().flatten()
        for m in model.modules()
        if isinstance(m, BackwardDeltaNet)
    ]
    if not gates:
        return None, None
    flat = torch.cat(gates)
    return flat.mean().item(), flat.max().item()


def trainable_state(model: FlowLM) -> dict[str, torch.Tensor]:
    return {
        k: p.detach().to(torch.bfloat16).cpu()
        for k, p in model.named_parameters()
        if p.requires_grad
    }


# Settings that may differ between the interrupted run and its continuation.
RESUME_FREE = {"resume", "resume_every", "save_every", "log_every", "log_jsonl"}
RESUME_FREE |= {"steps", "no_save", "out_dir", "device", "check_updates"}


def save_resume(path: Path, cfg: TrainConfig, step: int, model, opt, sched, gen):
    """Full training state, written to a temporary file first so that a crash
    during saving keeps the previous one."""
    state = {
        "config": asdict(cfg),
        "step": step,
        "model": {
            n: p.detach() for n, p in model.named_parameters() if p.requires_grad
        },
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "gen": gen.get_state(),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_resume(path: Path, cfg: TrainConfig, model, opt, sched, gen) -> int:
    """Restore ``save_resume``'s state in place; returns the step it was saved at."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    changed = [
        k
        for k, v in asdict(cfg).items()
        if k not in RESUME_FREE and state["config"].get(k) != v
    ]
    if changed:
        raise SystemExit(f"{path}: settings differ from the saved run: {changed}")
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state["model"].keys():
        raise SystemExit(f"{path}: parameters differ from the saved run")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(state["model"][n])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    gen.set_state(state["gen"])
    return state["step"]


def load_init(path: Path, cfg: TrainConfig, model: FlowLM) -> None:
    """Weights of a finished run's ``model.pt``; only ``self_cond`` may be new."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for key in ("model", "k", "noise_scale", "output", "no_input_rescale"):
        if ckpt["config"][key] != getattr(cfg, key):
            raise SystemExit(f"{path}: {key} differs from this run's")
    result = model.load_state_dict(ckpt["model"], strict=False)
    missing = set(result.missing_keys) - {"self_cond.weight"}
    if missing or result.unexpected_keys:
        raise SystemExit(f"{path}: {sorted(missing)}, {result.unexpected_keys}")
    print(f"initialized from {path} (step {ckpt['step']})", flush=True)


def train(cfg: TrainConfig) -> FlowLM:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    base, tok = load_text_model(
        cfg.model, device=cfg.device, dtype=getattr(torch, cfg.dtype)
    )
    model = FlowLM(
        base,
        cfg.k,
        cfg.bidirectional,
        cfg.deltanet_backward,
        cfg.noise_scale,
        input_rescale=not cfg.no_input_rescale,
        output=cfg.output,
        vocab_size=len(tok),
        self_cond=cfg.self_cond,
    ).train()
    if cfg.init_from:
        load_init(Path(cfg.init_from), cfg, model)
    amp = torch.autocast(base.device.type, torch.bfloat16, enabled=cfg.autocast)
    if cfg.grad_ckpt:
        model.enable_grad_ckpt()
    stream = tokenize_to_stream(openwebtext(cfg.shard, cfg.num_docs), tok)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]  # no E
    params = [p for _, p in named]
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in named if not is_new_param(n)], "lr": cfg.lr},
            {
                "params": [p for n, p in named if is_new_param(n)],
                "lr": cfg.new_param_lr,
            },
        ],
        fused=base.device.type == "cuda",
    )
    warmup = max(1, cfg.warmup_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    out = Path(cfg.out_dir)
    print(
        f"trainable params: {sum(p.numel() for p in params):,}; stream: {len(stream):,}"
    )
    initial = [p.detach().cpu().clone() for p in params] if cfg.check_updates else None

    # Fixed held-out batch for diagnostics, so log lines are comparable across steps.
    eval_stream = tokenize_to_stream(openwebtext(cfg.eval_shard, cfg.eval_docs), tok)
    eval_gen = torch.Generator().manual_seed(cfg.seed + 1)
    eval_ctx, eval_p, eval_canvas = sample_batch(
        eval_stream, cfg.k, cfg.window_len, cfg.eval_tokens, eval_gen
    )
    eval_ctx, eval_canvas = eval_ctx.to(base.device), eval_canvas.to(base.device)
    print(f"eval batch: {tuple(eval_canvas.shape)} canvas tokens")
    log_path = Path(cfg.log_jsonl) if cfg.log_jsonl else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    start, resume_path = 0, out / "resume.pt"
    if cfg.resume and resume_path.exists():
        start = load_resume(resume_path, cfg, model, opt, sched, gen)
        print(f"resumed from {resume_path} at step {start}", flush=True)

    t0 = t_last = time.time()
    seen = seen_last = 0
    for step in range(start + 1, cfg.steps + 1):
        context, p, canvas = sample_batch(
            stream, cfg.k, cfg.window_len, cfg.tokens_per_batch, gen
        )
        context, canvas = context.to(base.device), canvas.to(base.device)
        with amp:
            loss = flow_loss(
                model, context, p, canvas, cfg.t_dist, gen, cfg.t_mean, cfg.t_std
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        seen += context.numel() + canvas.numel()
        if step % cfg.log_every == 0 or step == 1:
            rate = (seen - seen_last) / (time.time() - t_last)  # excludes eval time
            elapsed = time.time() - t0
            peak = None
            if base.device.type != "cpu":
                peak = torch.accelerator.max_memory_allocated(base.device) / 1e9
            mem = f" | peak mem {peak:.1f} GB" if peak is not None else ""
            print(
                f"step {step} loss {loss.item():.3e} "
                f"batch {tuple(canvas.shape[:1])} len {context.shape[1] + cfg.k} "
                f"{rate:,.0f} tok/s{mem}",
                flush=True,
            )
            with amp:
                diag = evaluate_at_t(model, eval_ctx, eval_p, eval_canvas, tok)
            print(f"  eval {format_eval(diag)}", flush=True)
            if log_path:
                gate_mean, gate_max = gate_stats(model)
                record = {
                    "step": step,
                    "loss": loss.item(),
                    "lr": opt.param_groups[0]["lr"],
                    "tok_s": rate,
                    "peak_mem_gb": peak,
                    "elapsed_s": elapsed,
                    "gate_mean_abs": gate_mean,
                    "gate_max_abs": gate_max,
                    **diag,
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
            t_last, seen_last = time.time(), seen
        if cfg.resume_every and step % cfg.resume_every == 0:
            out.mkdir(parents=True, exist_ok=True)
            save_resume(resume_path, cfg, step, model, opt, sched, gen)
        final = step == cfg.steps
        periodic = cfg.save_every and step % cfg.save_every == 0
        if (final or periodic) and not cfg.no_save:
            out.mkdir(parents=True, exist_ok=True)
            state = model.state_dict() if final else trainable_state(model)
            torch.save(
                {"config": asdict(cfg), "step": step, "model": state},
                out / ("model.pt" if final else f"step_{step}.pt"),
            )
    if initial is not None:
        changed = sum(
            (p.detach().cpu() != p0).sum().item()
            for p, p0 in zip(params, initial, strict=True)
        )
        print(f"params changed: {changed / sum(p.numel() for p in params):.1%}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in asdict(TrainConfig()).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action="store_true")
        else:
            kind = (
                int if name == "num_docs" else type(value) if value is not None else str
            )
            parser.add_argument(flag, type=kind, default=value)
    train(TrainConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
