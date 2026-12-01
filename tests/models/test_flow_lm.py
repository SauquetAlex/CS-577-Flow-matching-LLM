import torch

from flowlm.models.flow_lm import FlowLM


def test_causal_clean_canvas_reproduces_base_model(tiny_base):
    # Causal mask + clean canvas (x_t = E[y]) + e(t) = 0 at init must give the
    # base model's hidden states: the canvas path doesn't alter the model.
    model = FlowLM(tiny_base, k=4, bidirectional=False)
    dev = tiny_base.device
    ids = torch.randint(
        0, 64, (2, 3 + 2 * 4 + 4), generator=torch.Generator().manual_seed(0)
    ).to(dev)
    context, canvas = ids[:, :-4], ids[:, -4:]  # prompt 3 | 2 finished | 1 canvas
    with torch.no_grad():
        out = model(context, 3, model.embed(canvas), torch.ones(2, device=dev))
        ref = tiny_base.model(input_ids=ids).last_hidden_state[:, -4:]
    torch.testing.assert_close(out, model.head(ref), rtol=1e-4, atol=1e-5)
