"""Training loop for the flow model (layout A).

Each step samples a batch (``flowlm.data.windows.sample_batch``), computes the
flow loss (``flowlm.training.loss``), and takes an AdamW step on everything
except the frozen embedding E.

Usage:
    uv run python -m flowlm.training.train --steps 100 --window-len 512 \
        [--bidirectional] [--deltanet-backward]
"""

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from flowlm.data.sources import openwebtext, tokenize_to_stream
from flowlm.data.windows import sample_batch
from flowlm.models.base import DEFAULT_MODEL, load_text_model
from flowlm.models.flow_lm import FlowLM
from flowlm.training.loss import flow_loss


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
    lr: float = 1e-5
    steps: int = 1000
    log_every: int = 10
    save_every: int = 0  # 0: only at the end
    no_save: bool = False  # skip checkpoints (e.g. smoke tests)
    out_dir: str = "checkpoints/run"
    shard: int = 0
    num_docs: int | None = None  # None: whole shard
    seed: int = 0


def train(cfg: TrainConfig) -> FlowLM:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    base, tok = load_text_model(
        cfg.model, device=cfg.device, dtype=getattr(torch, cfg.dtype)
    )
    model = FlowLM(base, cfg.k, cfg.bidirectional, cfg.deltanet_backward).train()
    stream = tokenize_to_stream(openwebtext(cfg.shard, cfg.num_docs), tok)
    params = [p for p in model.parameters() if p.requires_grad]  # E excluded
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    out = Path(cfg.out_dir)
    print(
        f"trainable params: {sum(p.numel() for p in params):,}; stream: {len(stream):,}"
    )

    t0, seen = time.time(), 0
    for step in range(1, cfg.steps + 1):
        context, p, canvas = sample_batch(
            stream, cfg.k, cfg.window_len, cfg.tokens_per_batch, gen
        )
        context, canvas = context.to(base.device), canvas.to(base.device)
        loss = flow_loss(model, context, p, canvas, cfg.t_dist, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        seen += context.numel() + canvas.numel()
        if step % cfg.log_every == 0 or step == 1:
            rate = seen / (time.time() - t0)
            mem = ""
            if base.device.type != "cpu":
                peak = torch.accelerator.max_memory_allocated(base.device) / 1e9
                mem = f" | peak mem {peak:.1f} GB"
            print(
                f"step {step} loss {loss.item():.3e} "
                f"batch {tuple(canvas.shape[:1])} len {context.shape[1] + cfg.k} "
                f"{rate:,.0f} tok/s{mem}",
                flush=True,
            )
        save = (cfg.save_every and step % cfg.save_every == 0) or step == cfg.steps
        if save and not cfg.no_save:
            out.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"config": asdict(cfg), "step": step, "model": model.state_dict()},
                out / "model.pt",
            )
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
