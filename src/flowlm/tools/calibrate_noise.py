"""Pick the flow-noise scale from the embedding matrix alone.

For noise X_0 ~ N(0, (m * std(E))^2 I), the canvas X_t = t E[y] + (1 - t) X_0
reveals a token once its nearest embedding (of X_t / t) is the right one. This
prints that "input accuracy" for several multiples m and times t, then finds the
m at which it crosses 50% at ``--target-t``: the information then appears
mid-flow instead of at the start or end. Only E is loaded, not the model.

Usage: uv run python -m flowlm.tools.calibrate_noise [--model ...] [--target-t 0.5]
"""

import argparse
import json
import math

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open

from flowlm.data.sources import openwebtext, tokenize_to_stream
from flowlm.device import resolve_device
from flowlm.models.base import DEFAULT_MODEL, load_tokenizer
from flowlm.models.decode import nearest_tokens

KEY_SUFFIX = "embed_tokens.weight"


def load_embedding(name: str) -> torch.Tensor:
    """The input embedding matrix of a Hub checkpoint, read without the model."""
    files = list_repo_files(name)
    index = [f for f in files if f.endswith(".safetensors.index.json")]
    if index:
        with open(hf_hub_download(name, index[0])) as fh:
            weight_map = json.load(fh)["weight_map"]
        key = next(k for k in weight_map if k.endswith(KEY_SUFFIX))
        path = hf_hub_download(name, weight_map[key])
    else:
        path = hf_hub_download(
            name, next(f for f in files if f.endswith(".safetensors"))
        )
    with safe_open(path, "pt") as f:
        names = f.keys()
        key = next(k for k in names if k.endswith(KEY_SUFFIX))
        return f.get_tensor(key)


def input_accuracy(
    e: torch.Tensor, ids: torch.Tensor, std: float, t: float, seed: int = 0
) -> float:
    """Fraction of tokens whose nearest embedding to X_t / t is the true one."""
    g = torch.Generator().manual_seed(seed)
    x1 = e[ids]
    x0 = std * torch.randn(x1.shape, generator=g).to(x1)
    x_t = t * x1 + (1 - t) * x0
    return (nearest_tokens(x_t / t, e) == ids).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--target-t", type=float, default=0.5)
    parser.add_argument("--tokens", type=int, default=512, help="sampled text tokens")
    args = parser.parse_args()

    device = resolve_device(args.device)
    tok = load_tokenizer(args.model)
    e = load_embedding(args.model).float()[: len(tok)].to(device)  # real tokens only
    stream = tokenize_to_stream(openwebtext(0, num_docs=200), tok)
    g = torch.Generator().manual_seed(0)
    ids = stream[torch.randint(0, len(stream), (args.tokens,), generator=g)].long()
    ids = ids.to(device)
    base = e.std().item()
    print(f"{args.model}: E {tuple(e.shape)}, std(E) = {base:.4f}\n")

    ts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print("noise std       " + "".join(f"  t={t:<4}" for t in ts))
    for m in [1, 2, 4, 6, 8, 12, 1 / base]:
        accs = [input_accuracy(e, ids, m * base, t) for t in ts]
        label = f"x{m:.1f} ({m * base:.3f})"
        print(f"{label:15} " + "".join(f"{a:8.0%}" for a in accs))

    # Accuracy falls as the noise grows: bisect log(m) for 50% at target t.
    lo, hi = math.log(0.1), math.log(200.0)
    for _ in range(20):
        mid = (lo + hi) / 2
        if input_accuracy(e, ids, math.exp(mid) * base, args.target_t) > 0.5:
            lo = mid
        else:
            hi = mid
    m = math.exp((lo + hi) / 2)
    print(
        f"\n50% input accuracy at t = {args.target_t}: "
        f"noise std = {m:.2f} x std(E) = {m * base:.4f}"
    )


if __name__ == "__main__":
    main()
