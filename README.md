# CS-577-Flow-matching-LLM

Exploring flow matching on top of a modified [Qwen3.5](https://huggingface.co/Qwen) language model. This is a project for CS-577 at Purdue University.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --locked
```

## Loading the model

We use [`Qwen/Qwen3.5-0.8B-Base`](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) as a **text-only** causal LM. The Hub checkpoint is multimodal, so `flowlm` builds only the text model from its `text_config`; the vision tower and MTP head are never instantiated (their weights are skipped at load time).

The first load downloads ~1.75 GB from the Hugging Face Hub into `~/.cache/huggingface/`. No account is needed; setting `HF_TOKEN` only raises the download rate limit.

From Python:

```python
import torch
from flowlm.models.base import load_text_model, greedy_generate

# device defaults to $FLOWLM_DEVICE (see below); or pass device="cuda" / "mps" / ...
model, tokenizer = load_text_model(dtype=torch.float32)
print(greedy_generate(model, tokenizer, "The capital of France is", max_new_tokens=30))
```

### Choosing the device

Nothing auto-detects hardware. The device is, in order of priority:

1. an explicit `device=` argument,
2. the `FLOWLM_DEVICE` environment variable (any string `torch.device` accepts),
3. `FLOWLM_DEVICE` from a `.env` file,
4. `cpu`.

The easiest way to set your machine's default is a `.env` file in the repo root (it is gitignored, so each person keeps their own):

```bash
cp .env.example .env
# then edit it, e.g.
#   FLOWLM_DEVICE=mps    # Apple silicon
#   FLOWLM_DEVICE=cuda   # NVIDIA GPU (or cuda:1, ...)
```

`flowlm` reads the nearest `.env` (searching upward from the current directory) when it is imported, so this applies to scripts and `uv run pytest` alike. A variable set in the shell overrides the file, e.g. a one-off `FLOWLM_DEVICE=cpu uv run pytest`. `HF_TOKEN` can go in the same file.

`load_text_model` returns a `transformers` `Qwen3_5ForCausalLM` in eval mode. The input embedding and the LM head share one weight matrix, so `model.lm_head.weight is model.model.embed_tokens.weight`. Read model dimensions from `model.config` (e.g. `hidden_size`, `layer_types`) instead of hardcoding them.

`transformers` will warn that the Gated DeltaNet layers are using its pure-PyTorch fallback because `flash-linear-attention` / `causal_conv1d` are not installed. The output is correct, just slower; we deliberately avoid hardware-specific kernels.

## Code layout

```
src/flowlm/
  device.py                 # torch device: argument > $FLOWLM_DEVICE > cpu
  data/
    sources.py              # any HF dataset (OpenWebText preset) -> EOS-joined token stream
    windows.py              # training batches: [prompt][finished canvases][noisy canvas]
  models/
    base.py                 # load Qwen3.5 as a text-only causal LM
    flow_lm.py              # FlowLM: base model + time embedding + output head
    canvas_mask.py          # block attention mask (bidirectional switch)
    time_embedding.py       # e(t): sin/cos -> MLP, zero-initialized output
    backward_deltanet.py    # optional right-to-left DeltaNet read of the noisy canvas
  training/
    loss.py                 # flow-matching loss: X_t = t E[y] + (1 - t) X_0, MSE to E[y]
    train.py                # training loop + CLI
  eval/                     # quality metrics M1-M4 vs base Qwen (see run_eval.py)
  tools/
    ablate.py               # ablation grid: one training run + eval per row
```

## Training

```bash
uv run python -m flowlm.training.train --steps 100 --window-len 512 --tokens-per-batch 2048 \
    [--bidirectional] [--deltanet-backward]
```

Full fine-tuning of the 0.8B model in float32 needs ~13 GB for weights, gradients and AdamW state before activations, so real runs need a GPU.

## Running tests

```bash
uv run pytest          # fast tests: tiny random model, no download (what CI runs)
uv run pytest --slow   # also the slow ones: pretrained 0.8B model, short training
```

## Before pushing

Use these checks locally before pushing. GitHub CI runs the same checks (and the fast tests) on every pull request, and PRs can’t be merged until they pass.

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest
```

## Ablations and evaluation

```bash
uv run python -m flowlm.tools.ablate --phase all --best auto   # train + evaluate each run into runs/<id>/
uv run python -m flowlm.eval.run_eval --base                    # base Qwen reference (or --ckpt runs/<id>)
uv run python -m flowlm.eval.aggregate                          # runs/*/eval.json -> summary + figs
```

Checkpoints in `runs/` are gitignored. The 0.8B results (10 runs at 2,500 steps, one seed each, plus base Qwen) are kept in `results/ablations-0.8b/`:

```
results/ablations-0.8b/
  README.md                 # key: what each run changes, what each column means, findings
  summary.md, summary.csv   # one row per run: M1 denoising, M2 next-canvas acc, M3 gen PPL, M4 GLUE probes
  figs/                     # loss, accuracy and PPL curves (PDF)
  best.json                 # arch run the one-factor runs build on, and the rule that picked it
  <id>/                     # config.json, train.jsonl (training log), eval*.json
```
