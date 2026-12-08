import json
import time
from pathlib import Path

import torch

from flowlm.eval import genppl, prompts
from flowlm.generation.generate import generate
from flowlm.models.checkpoint import load_checkpoint
from flowlm.models.decode import decode_vocab

model, tok, _ = load_checkpoint("runs/4b_ce/step_20000.pt")
dev = model.embed.weight.device
vocab = decode_vocab(tok)
ps = prompts.m3_prompts(None, None, Path("runs/4b/eval_cache"))
judge = genppl.Gpt2Judge(dev)
results, texts = {}, {}
for n, keep in [(1, 16), (16, 4), (32, 16), (64, 16)]:
    name = f"N{n}_keep{keep}"
    gen = torch.Generator().manual_seed(0)
    parts, t0 = [], time.time()
    for s in range(0, len(ps), 64):
        ids = torch.stack(ps.prefixes[s : s + 64]).to(dev)
        start = ids.shape[1]
        while ids.shape[1] < start + 128:
            new = generate(model, ids, 1, n, vocab, gen)[:, :keep]
            ids = torch.cat([ids, new], dim=1)
        parts.append(ids[:, start : start + 128].cpu())
    toks = torch.cat(parts)
    sample = genppl.Samples(toks, toks.numel() / (time.time() - t0))
    r = genppl.score_samples(sample, ps, tok, judge)
    results[name], texts[name] = r, toks
    ppl, ent, top = r["ppl"]["mean"], r["entropy"]["mean"], r["top_token"]
    print(f"\n### {name}: ppl {ppl:.1f}  entropy {ent:.2f}  top {top!r}", flush=True)
    for i in range(2):
        print(f"  TEXT {i}:", tok.decode(toks[i].tolist()), flush=True)
    Path("runs/4b_ce/extra_eval.json").write_text(json.dumps(results, indent=1))
for i in range(2):
    print(f"\nPROMPT {i}:", tok.decode(ps.prefixes[i].tolist()))
    print(f"HUMAN {i}:", tok.decode(ps.targets[i].tolist()))
torch.save(texts, "runs/4b_ce/extra_tokens.pt")
