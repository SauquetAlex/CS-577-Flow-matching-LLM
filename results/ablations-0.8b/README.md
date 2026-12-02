# Ablations on Qwen3.5-0.8B

This folder holds the results of 10 flow runs and the untouched base Qwen, with the table in `summary.md` and the figures in `figs/`. The sections below describe what each run changes, how to read the table, and what the results show.

## Runs

All runs train for 2,500 steps of 4,096 tokens (window 512) on OpenWebText shard 0 with seed 0 and K = 16. The trunk uses LR 1e-5 and the new parameters (gate, head, time embedding) use 1e-4, both after 125 warmup steps. The shared settings are in `common.json`, and each run's full config is in `<id>/config.json`.

The first four runs form a 2x2 grid over the architecture. They all use noise scale 8, t ~ logit-normal(0, 1) and the c_in input rescale, and differ only in these two switches:

| id | bidirectional canvas attention | backward DeltaNet |
|---|---|---|
| A00 | off | off |
| A10 | on | off |
| A01 | off | on |
| A11 | on | on |

Since A10 had the best held-out accuracy at t = 0.5 (`best.json`), the remaining runs each start from A10 and change one setting:

| id | change from A10 |
|---|---|
| R0 | c_in input rescale off |
| N4 | noise std = 4 × std(E) instead of 8 |
| N16 | noise std = 16 × std(E) |
| TU | t ~ uniform(0, 1) |
| TN | t ~ logit-normal(0, 0.5), with more t near 0.5 |
| TW | t ~ logit-normal(0, 2.0), with more t near 0 and 1 |

Scaling the noise by c has the same effect as shifting logit(t) by -ln c, so N4 and N16 already cover shifts in the center of the t distribution. TN and TW therefore change only its spread.

## Reading `summary.md`

Every metric is computed on held-out text from OpenWebText shard 79, and the flow rows use 16 Euler steps per canvas.

| column | what it measures | better |
|---|---|---|
| M3 PPL | GPT-2 Large perplexity of 128-token continuations of 64-token prompts (128 prompts) | closer to the human row |
| entropy | mean unigram entropy of those continuations | closer to the human row |
| M2 acc | % of the next 16 tokens matched exactly, given a held-out prefix (500 prompts) | higher |
| SST-2, MNLI-m | dev accuracy (%) of a linear probe on frozen features | higher; compare with base |
| M1 acc @ t* | % of tokens denoised correctly at t*, the t where the noisy input alone decodes 50% correctly | higher |
| tok/s | generation speed | higher |

The `human` row scores the true continuations. Of the two base rows, `base (ancestral)` samples at T = 1 and is the direct comparison for the flow runs, which also sample, while `base (greedy)` gives an upper reference.

Because repetitive text also gets a low perplexity, M3 PPL should be read alongside entropy; a run with both low PPL and low entropy, like A00 or A11, has collapsed rather than improved. M1 is reported at t* instead of a fixed t because the noise scale changes how much information a given t carries, and t* puts every run on the same footing.

For M1 to M3, ± is the half-width of a bootstrap 95% CI over prompts. For SST-2 and MNLI-m, the value is the median over 3 probe seeds and ± is half their range. Runs whose intervals overlap are treated as tied.

## Findings

- Either bidirectional attention or the backward DeltaNet raises M1 from 18.2 (A00) to about 26–27 (A10, A01, A11). Using both gives no further gain.
- R0 (c_in rescale off) has the best M1 at 29.8, and its CI doesn't overlap A10's. This goes against the expected result, since the rescale was added to help, so it may need further testing before the rescale is removed.
- N16 and TW lower M1 (23.6 and 23.0), while N4, TU and TN tie with A10.
- M3 can't rank the runs yet. Every flow run's samples are less diverse than human text, and some collapse toward one rare token, so the best arch was picked by held-out accuracy instead (`best.json`).
- M2 is 1.4–2.6% for every flow run, against 4.9% for base Qwen sampling at T = 1.
- SST-2 probes stay at base level (82.7–84.3 vs 83.6). MNLI-m stays at base level for the causal runs (A00 66.9, A01 67.4 vs 67.4) and drops about 2 points for every bidirectional run (64.2–65.3).
- At 16 Euler steps the flow runs generate about 440 tok/s, or about 325 with the backward DeltaNet, compared with about 1,500 for base Qwen.

These results come from one seed per run and a short training budget, although most losses level off after about 1,500 steps (`figs/loss_vs_step.pdf`). The flow loss is MSE only, and tokens are decoded by nearest embedding.

## Files

```
summary.md, summary.csv   # the results table, one row per run or base mode
figs/                     # loss, accuracy and PPL curves (PDF)
best.json                 # arch run the one-factor runs build on, and the rule that picked it
common.json               # settings shared by every run
<id>/config.json          # full training config
<id>/train.jsonl          # training log: loss, LR, held-out diagnostics per t, |gate|
<id>/eval.json            # final metrics; eval_step_{n}_quick.json for A00-A11 checkpoints
```
