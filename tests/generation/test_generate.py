import torch

from flowlm.generation.generate import generate
from flowlm.models.flow_lm import FlowLM


def test_cached_generation_matches_uncached(tiny_base):
    # The cache (attention KV + DeltaNet state, copied per Euler step) must not
    # change the result: same tokens as recomputing the whole context each step.
    model = FlowLM(tiny_base, k=4, bidirectional=True, deltanet_backward=True).eval()
    for name, param in model.named_parameters():
        if name.endswith(".gate"):  # nonzero so the backward read matters
            torch.nn.init.normal_(param)
    # A normal-size head: with the near-zero init every prediction decodes to the
    # same token, and the comparison below would pass trivially.
    torch.nn.init.normal_(model.head.weight, std=0.1)
    prompt = torch.randint(0, 64, (2, 7), generator=torch.Generator().manual_seed(0))
    prompt = prompt.to(tiny_base.device)  # 7 = prompt 3 + one finished canvas of 4
    runs = [
        generate(
            model,
            prompt,
            n_canvases=3,
            n_steps=4,
            vocab_size=64,
            generator=torch.Generator().manual_seed(1),
            use_cache=use_cache,
        )
        for use_cache in (False, True)
    ]
    assert runs[0].shape == (2, 12)
    assert runs[0].unique().numel() > 3  # outputs depend on the input
    assert torch.equal(runs[0], runs[1])
