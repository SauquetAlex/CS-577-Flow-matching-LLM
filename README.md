# CS-577-Flow-matching-LLM

Exploring flow matching on top of a modified [Qwen3.5](https://huggingface.co/Qwen) language model. This is a project for CS-577 at Purdue University.

A pretrained Qwen3.5 is fine-tuned to generate text 16 tokens at a time: each block (canvas) starts as Gaussian noise in the model's token-embedding space and is denoised with a few Euler steps of a flow, conditioned on the text before it. The main results are on Qwen3.5-4B ([Results](#results-qwen35-4b)).

## Setup

Target environment: the `nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04` container with [uv](https://docs.astral.sh/uv/) installed and an NVIDIA GPU. From the repo root:

```bash
bash setup.sh
```

`setup.sh`:

1. runs `uv sync --locked`, which downloads Python 3.14 (the container doesn't have it) and installs the exact dependency versions in `uv.lock` into `.venv/` (on Linux, PyTorch 2.15 built for CUDA 13; a few GB);
2. writes `.env` with `FLOWLM_DEVICE=cuda` if `nvidia-smi` sees a GPU, else `FLOWLM_DEVICE=cpu` (an existing `.env` is kept; see [Choosing the device](#choosing-the-device));
3. checks that PyTorch imports and, on `cuda`, that it sees the GPU.

Every command below is run from the repo root through `uv run`, which uses `.venv/`. Network access is needed: the base model, OpenWebText shards and the GPT-2 Large judge used by the metrics are downloaded from the Hugging Face Hub on first use (no account needed).

## Quick start

Check the install with the fast tests (tiny random model, no download, under a minute):

```bash
uv run pytest
```

A short end-to-end run on the GPU, using the 0.8B model and the same settings as the 4B runs below: train for 200 steps on 2,000 OpenWebText documents, then run the quick evaluation (64 prompts). This needs a GPU with ~16 GB of memory (the 0.8B ablations peaked at 13 GB with these settings). 200 steps is far too few for good text; the run only shows the pipeline working.

```bash
uv run python -m flowlm.training.train --output lm_head --bidirectional --autocast --grad-ckpt \
    --window-len 512 --tokens-per-batch 2048 --noise-scale 11.3 --steps 200 --warmup-steps 20 \
    --num-docs 2000 --log-every 20 --out-dir runs/smoke
uv run python -m flowlm.eval.run_eval --ckpt runs/smoke --quick    # -> runs/smoke/eval_quick.json
```

Training prints the loss and held-out denoising accuracy every `--log-every` steps and saves `runs/smoke/model.pt`. Reproducing the reported 4B numbers takes ~10 h of training per run on an H200 ([Training](#training)). The trained checkpoints are not included (they are 16 GB each), but every number reported below is in `results/` with its training log.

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
    flow_lm.py              # FlowLM: base model + time embedding + output head (+ self-conditioning)
    lm_head.py              # pretrained LM head output: chunked CE, expected embedding, argmax
    decode.py               # nearest-embedding decoding (linear head)
    checkpoint.py           # rebuild a FlowLM from a saved checkpoint
    canvas_mask.py          # block attention mask (bidirectional switch)
    time_embedding.py       # e(t): sin/cos -> MLP, zero-initialized output
    backward_deltanet.py    # optional right-to-left DeltaNet read of the noisy canvas
  training/
    loss.py                 # flow-matching loss: X_t = t E[y] + (1 - t) X_0; MSE (linear) or CE (LM head)
    train.py                # training loop + CLI
  generation/
    generate.py             # canvas-by-canvas generation: Euler steps on a cached context
  eval/                     # quality metrics M1-M4 vs base Qwen (see run_eval.py)
  tools/
    ablate.py               # ablation grid: one training run + eval per row
    calibrate_noise.py      # noise scale at which X_t alone decodes ~50% of tokens at t = 0.5
```

## Training

```bash
uv run python -m flowlm.training.train --steps 100 --window-len 512 --tokens-per-batch 2048 \
    [--bidirectional] [--deltanet-backward]
```

Full fine-tuning of the 0.8B model in float32 needs ~13 GB for weights, gradients and AdamW state before activations, so real runs need a GPU.

The two 4B runs below were trained on one H200 (~81 GB peak) with:

```bash
# run 1: pretrained LM head trained with cross-entropy
uv run python -m flowlm.training.train --model Qwen/Qwen3.5-4B-Base --output lm_head --bidirectional \
    --autocast --grad-ckpt --window-len 512 --noise-scale 11.3 --lr 1e-5 --warmup-steps 500 \
    --tokens-per-batch 8192 --steps 20001 --log-every 50 --save-every 2500 --out-dir runs/4b_ce
# run 2: continue from run 1 on another shard, with self-conditioning
uv run python -m flowlm.training.train --model Qwen/Qwen3.5-4B-Base --output lm_head --self-cond \
    --init-from runs/4b_ce/model.pt --shard 1 --bidirectional --autocast --grad-ckpt --window-len 512 \
    --noise-scale 11.3 --lr 1e-5 --warmup-steps 500 --tokens-per-batch 8192 --steps 20001 \
    --log-every 50 --save-every 5000 --out-dir runs/4b_sc
```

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

## Results (Qwen3.5-4B)

Two runs on `Qwen/Qwen3.5-4B-Base`, compared with the untouched model on held-out OpenWebText (shard 79). Both use the pretrained, tied LM head trained with cross-entropy, K = 16, bidirectional canvas attention and noise std 11.3 × std(E). Run 1 trains 20,000 steps from the pretrained model; run 2 continues it for 20,000 more steps on new data, with self-conditioning. Ranges are 95% bootstrap CIs over prompts.

| | M1 acc, t = 0.5 | M2 acc, N = 16 | Gen. PPL, N = 16 | entropy | tok/s |
|---|---|---|---|---|---|
| noisy input alone | 52.9 | – | – | – | – |
| run 1 (CE) | 59.0 (57.5–60.5) | 4.0 (3.4–4.6) | 780 (716–847) | 4.10 | 176 |
| run 2 (CE + self-conditioning) | **63.7** (62.3–65.2) | **4.7** (4.0–5.4) | **579** (526–633) | 4.03 | 176 |
| base Qwen, sampling (T = 1) | – | 6.3 (5.4–7.4) | 38.7 (34.8–42.5) | 4.29 | 1,307 |
| base Qwen, greedy | – | 9.1 (8.0–10.3) | 2.5 (2.3–2.7)* | 3.20 | 1,315 |
| human text | – | – | 16.5 (15.0–18.0) | 4.26 | – |

M1: % of canvas tokens recovered from X_t at t = 0.5. M2: % of the next 16 tokens matched exactly. Gen. PPL: GPT-2 Large perplexity of 128-token continuations, read with unigram entropy. N: Euler steps per canvas. \*Low because greedy text repeats itself (low entropy).

- The flow model beats decoding the noisy input alone, and run 2 improves on run 1 (M1 and PPL CIs don't overlap).
- Generation is still far from the base model: PPL 579 vs 38.7 when both sample.
- Most of run 2's PPL gain remains with self-conditioning switched off at generation (640), so the extra training accounts for most of it; with it on, M2 is higher, but the CIs overlap.
- Generation is ~7× slower than base Qwen at N = 16 in this implementation, which uses the reference (non-kernel) Gated DeltaNet path.

Details, the extra tests (N = 1/32/64, guess off) and all files: [`results/4b/README.md`](results/4b/README.md). The 0.8B ablations (MSE head): [`results/ablations-0.8b/README.md`](results/ablations-0.8b/README.md).
