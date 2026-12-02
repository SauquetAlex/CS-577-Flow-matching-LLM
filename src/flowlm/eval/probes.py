"""M4: frozen-feature linear probes on SST-2 and MNLI-m (dev accuracy).

Features are the final hidden states of a frozen model on clean text, mean-pooled
and last-token. The flow model reads the text as clean context through
``FlowLM._run(..., noisy_canvas=False)`` (a trunk the flow fine-tune changed);
the base Qwen runs as a plain causal LM, and its features are cached since they
never change. ``canvas_mask`` has no padding support, so inputs are batched by
exact length. The probe is a torch logistic regression with the L2 strength
picked on a held-out 10% of train, over 3 seeds (seed = split and init); we report
the median dev accuracy and the range, like RoBERTa.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

from flowlm.eval.canvas_acc import device_of
from flowlm.models.flow_lm import FlowLM

TASKS = ("sst2", "mnli_m")
L2_GRID = (1e-4, 1e-3, 1e-2)
SEEDS = (0, 1, 2)
MAX_LEN = 128
TRAIN_N = 20_000  # train subsample per task (feature extraction is slow)
POOLS = ("mean", "last")


@dataclass
class GlueTask:
    train_texts: list[str]
    train_y: torch.Tensor
    dev_texts: list[str]
    dev_y: torch.Tensor


def load_glue(task: str, train_n: int = TRAIN_N, seed: int = 0) -> GlueTask:
    """SST-2 or MNLI-matched, train subsampled to ``train_n``; dev sets are GLUE dev."""

    def get(config: str, split: str) -> Dataset:
        ds = load_dataset("nyu-mll/glue", config, split=split)
        if not isinstance(ds, Dataset):
            raise TypeError(f"expected a Dataset, got {type(ds).__name__}")
        return ds

    def texts(ds: Dataset) -> list[str]:
        if task == "sst2":
            return list(ds["sentence"])
        return [
            f"{p}\n{h}" for p, h in zip(ds["premise"], ds["hypothesis"], strict=True)
        ]

    if task == "sst2":
        train, dev = get("sst2", "train"), get("sst2", "validation")
    elif task == "mnli_m":
        train, dev = get("mnli", "train"), get("mnli", "validation_matched")
    else:
        raise ValueError(f"unknown task {task!r}")
    train = train.shuffle(seed=seed).select(range(min(train_n, len(train))))
    return GlueTask(
        texts(train),
        torch.tensor(train["label"]),
        texts(dev),
        torch.tensor(dev["label"]),
    )


@torch.no_grad()
def extract_features(
    model,
    token_ids: list[list[int]],
    batch_tokens: int = 4096,
    max_batch: int = 128,
) -> dict[str, torch.Tensor]:
    """``{"mean", "last"}``, each ``(n, d)`` float32 on CPU.

    Batches hold equal-length inputs. ``model`` is a FlowLM (text as clean
    context) or a causal LM (plain forward).
    """
    dev = device_of(model)
    by_len: dict[int, list[int]] = {}
    for i, ids in enumerate(token_ids):
        by_len.setdefault(len(ids), []).append(i)
    feats = {pool: [None] * len(token_ids) for pool in POOLS}
    for length, idx in by_len.items():
        size = max(1, min(max_batch, batch_tokens // length))
        for s in range(0, len(idx), size):
            chunk = idx[s : s + size]
            x = torch.tensor([token_ids[i] for i in chunk], device=dev)
            if isinstance(model, FlowLM):
                hidden = model._run(model.embed(x), length % model.k, None, False)
            else:
                hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
            hidden = hidden.float()
            pooled = {"mean": hidden.mean(1), "last": hidden[:, -1]}
            for pool in POOLS:
                for row, i in enumerate(chunk):
                    feats[pool][i] = pooled[pool][row].cpu()
    return {pool: torch.stack(rows) for pool, rows in feats.items()}  # ty: ignore[invalid-argument-type]


def tokenize(
    tokenizer: PreTrainedTokenizerBase, texts: list[str], max_len: int = MAX_LEN
) -> list[list[int]]:
    """Token ids per text, truncated to ``max_len``; never empty."""
    ids = tokenizer(
        texts, add_special_tokens=False, truncation=True, max_length=max_len
    )["input_ids"]
    pad = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else 0
    return [x or [pad] for x in ids]


def task_features(
    model,
    tokenizer: PreTrainedTokenizerBase,
    task: str,
    data: GlueTask,
    cache_dir: Path | None = None,
) -> dict:
    """Train and dev features (both poolings) and labels; cached if ``cache_dir``."""

    def compute() -> dict:
        out: dict = {"train_y": data.train_y, "dev_y": data.dev_y}
        for split, texts in (("train", data.train_texts), ("dev", data.dev_texts)):
            out[split] = extract_features(model, tokenize(tokenizer, texts))
        return out

    if cache_dir is None:
        return compute()
    path = Path(cache_dir) / f"probe_feats_base_{task}_n{len(data.train_texts)}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    out = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def fit_logreg(
    x: torch.Tensor,
    y: torch.Tensor,
    l2: float,
    seed: int,
    max_iter: int = 200,
) -> torch.Tensor:
    """Weights ``(d + 1, C)`` (last row = bias) of an L2 logistic regression."""
    n_classes = int(y.max()) + 1
    g = torch.Generator().manual_seed(seed)
    w = (1e-2 * torch.randn(x.shape[1] + 1, n_classes, generator=g)).to(x)
    w.requires_grad_()
    opt = torch.optim.LBFGS(
        [w], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        logits = x @ w[:-1] + w[-1]
        loss = torch.nn.functional.cross_entropy(logits, y) + l2 * w[:-1].pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def accuracy(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> float:
    return float(((x @ w[:-1] + w[-1]).argmax(-1) == y).float().mean())


def _standardize(train: torch.Tensor, *others: torch.Tensor):
    mu, sd = train.mean(0), train.std(0).clamp_min(1e-6)
    return [(t - mu) / sd for t in (train, *others)]


def run_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_dev: torch.Tensor,
    y_dev: torch.Tensor,
    seeds: tuple[int, ...] = SEEDS,
    l2_grid: tuple[float, ...] = L2_GRID,
    device: str | torch.device = "cpu",
) -> dict:
    """Per seed: pick L2 on a 10% held-out split, refit on all train, score dev."""
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_dev, y_dev = x_dev.to(device), y_dev.to(device)
    accs, l2s, vals = [], [], []
    for seed in seeds:
        perm = torch.randperm(
            len(x_train), generator=torch.Generator().manual_seed(seed)
        )
        n_val = max(1, len(perm) // 10)
        val_idx, fit_idx = perm[:n_val].to(device), perm[n_val:].to(device)
        xf, xv = _standardize(x_train[fit_idx], x_train[val_idx])
        scores = [
            accuracy(fit_logreg(xf, y_train[fit_idx], l2, seed), xv, y_train[val_idx])
            for l2 in l2_grid
        ]
        best = int(np.argmax(scores))
        xt, xd = _standardize(x_train, x_dev)
        w = fit_logreg(xt, y_train, l2_grid[best], seed)
        accs.append(accuracy(w, xd, y_dev))
        l2s.append(l2_grid[best])
        vals.append(scores[best])
    return {
        "acc": float(np.median(accs)),
        "min": min(accs),
        "max": max(accs),
        "accs": accs,
        "l2": l2s,
        "val_acc": float(np.median(vals)),
    }


def fit_m4(
    feats: dict[str, dict],
    device: str | torch.device = "cpu",
    seeds: tuple[int, ...] = SEEDS,
) -> dict:
    """Per task: probe results for each pooling and ``best`` (higher held-out acc)."""
    out = {}
    for task, f in feats.items():
        res = {
            pool: run_probe(
                f["train"][pool],
                f["train_y"],
                f["dev"][pool],
                f["dev_y"],
                seeds,
                device=device,
            )
            for pool in POOLS
        }
        best = max(POOLS, key=lambda p: res[p]["val_acc"])
        out[task] = {**res, "best": best, "acc": res[best]["acc"]}
    return out


def extract_m4(
    model,
    tokenizer: PreTrainedTokenizerBase,
    loader: Callable[[str], GlueTask] = load_glue,
    cache_dir: Path | None = None,
    tasks: tuple[str, ...] = TASKS,
) -> dict[str, dict]:
    """Features for every task. ``cache_dir`` is set only for the base model."""
    return {
        task: task_features(model, tokenizer, task, loader(task), cache_dir)
        for task in tasks
    }
