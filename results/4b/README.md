# Qwen3.5-4B: flow model with the LM head (CE), and self-conditioning

Two training runs on `Qwen/Qwen3.5-4B-Base`, evaluated against the untouched base model. The checkpoints (`.pt`) are not in the repo.

## Runs

Both runs use the pretrained, tied LM head trained with cross-entropy (`--output lm_head`), K = 16, bidirectional canvas attention in the 8 full-attention layers (DeltaNet layers causal, no backward DeltaNet), noise std = 11.3 × std(E) (calibrated with `flowlm.tools.calibrate_noise`), t ~ logit-normal(0, 1), window 512, 8,192 tokens per step, AdamW with LR 1e-5 (new parameters 1e-4), 500 warmup steps and then a constant LR, float32 weights with bf16 autocast and gradient checkpointing. Each ran on one H200.

| folder | run | starts from | data | steps | time |
|---|---|---|---|---|---|
| `run1_ce/` | CE | pretrained Qwen3.5-4B-Base | OWT shard 0 | 20,000 | 10.2 h |
| `run2_sc/` | CE + self-conditioning (`--self-cond`) | run 1's final weights (`--init-from`; new optimizer) | OWT shard 1 | 20,000 more | 11.9 h |
| `base/` | untouched Qwen3.5-4B-Base | – | – | – | – |

The full configs are in each `eval_step_20000.json` under `meta.config`.

## Files

```
run1_ce/eval_step_20000.json   # M1, M2, M3 of run 1
run1_ce/extra_eval.json, .txt  # extra M3 tests on run 1 (see below); .txt has sample text
run2_sc/eval_step_20000.json   # M1, M2, M3 of run 2 (generation reads the previous guess)
run2_sc/eval_noguess.json      # M2, M3 of run 2 with the self-conditioning layer removed
base/eval.json                 # M2, M3 of base Qwen (greedy, and ancestral sampling at T = 1)
run*/train.jsonl               # one line per 50 steps: loss, LR, tok/s, held-out diagnostics per t
logs/                          # terminal output, and the scripts run outside the package
```

In `train.jsonl`, `per_t` holds, for t in (0, 0.25, 0.5, 0.75, 0.9) on a fixed held-out batch (608 canvas tokens, shard 79): `acc` (argmax accuracy), `input_acc` (accuracy of decoding the noisy input alone) and, in run 2, `acc_sc` (accuracy of a second pass that reads the first pass's guess). Run 2's steps restart at 1; add 20,001 for a continuous axis.

`logs/extra.py` produced `run1_ce/extra_eval.*`: each canvas is generated from scratch (no cache across canvases), so its speeds are not comparable and are left out. `logs/noguess.py` produced `run2_sc/eval_noguess.json`. `logs/plot_both.py` draws both runs' training curves.

## Metrics

All on held-out OpenWebText shard 79, as in `results/ablations-0.8b/README.md`: M1 denoising accuracy at fixed t, M2 exact accuracy of the next 16 tokens (500 prompts), M3 GPT-2 Large perplexity, unigram entropy and tok/s of 128-token continuations (128 prompts). Ranges are 95% bootstrap CIs over prompts (M1: over sequences).

## Results

| | M1 t = 0.5 | M2 N = 4 | M2 N = 16 | PPL N = 4 | PPL N = 16 | entropy N = 16 | tok/s N = 16 |
|---|---|---|---|---|---|---|---|
| noisy input alone | 52.9 | – | – | – | – | – | – |
| run 1 (CE) | 59.0 (57.5–60.5) | 4.2 (3.6–4.9) | 4.0 (3.4–4.6) | 1,515 (1,402–1,633) | 780 (716–847) | 4.10 | 176 |
| run 2, guess off | 63.7* | 3.7 (3.2–4.3) | 3.7 (3.1–4.2) | 1,095 (1,017–1,182) | 640 (579–708) | 4.12 | 176 |
| run 2 (CE + SC) | 63.7 (62.3–65.2) | 4.7 (4.0–5.4) | 4.7 (4.0–5.4) | 1,173 (1,049–1,289) | 579 (526–633) | 4.03 | 176 |
| base, ancestral | – | – | 6.3 (5.4–7.4) | – | 38.7 (34.8–42.5) | 4.29 | 1,307 |
| base, greedy | – | – | 9.1 (8.0–10.3) | – | 2.5 (2.3–2.7) | 3.20 | 1,315 |
| human text | – | – | – | – | 16.5 (15.0–18.0) | 4.26 | – |

\* M1 never uses the guess, so it is the same with and without it. Base Qwen and human text are listed under the N = 16 columns: base Qwen generates one token per pass, so it has one value per decoding mode.

M2 with N = 1 (one Euler step): 9.1% (run 1) and 8.7% (run 2, with or without the guess, since step 1 has none).

Extra M3 tests on run 1 (N = 16 for reference: PPL 780):

| setting | PPL | entropy |
|---|---|---|
| N = 1 | 3.1 (3–4) | 0.45 (collapses into repeated `,` and `the`) |
| N = 16, keep only the first 4 tokens of each canvas | 543 (483–608) | 4.03 |
| N = 32 | 590 (539–640) | 4.09 |
| N = 64 | 704 (643–764) | 4.08 |

## Findings

- Both runs beat decoding the noisy input alone at t = 0.25 and 0.5, and run 2 improves M1 at t = 0.5 by 4.7 points over run 1. Neither run improves t = 0 or t = 0.25 much.
- Run 2 lowers PPL at N = 16 from 780 to 579 (CIs don't overlap). Most of it remains without the guess (640), so the extra training accounts for most of the gain; the guess-on and guess-off CIs overlap, both for PPL and M2.
- With the guess, M2 rises from 3.7% to 4.7% at N = 4 and 16, but PPL at N = 4 is slightly worse (1,173 vs 1,095). In training the guess comes from the same t; in generation it comes from the previous step, which is far away when N is small.
- Generation stays far from base Qwen: PPL 579 vs 38.7 for ancestral sampling.
- More Euler steps help only up to a point: PPL is 780 at N = 16, 590 at N = 32 and 704 at N = 64.
- N = 1 picks each slot independently and degenerates into repetition, so its low PPL is meaningless.
- Generation is about 7× slower than base Qwen at N = 16. Most of it is likely the reference (non-kernel) DeltaNet path, which pads each 16-token canvas to a 64-token chunk and loops over it in Python, while base Qwen takes the single-token path. This was not profiled.

These come from one seed per setting. Run 2 changes two things at once (more data and self-conditioning); `eval_noguess.json` separates them at generation time only.
