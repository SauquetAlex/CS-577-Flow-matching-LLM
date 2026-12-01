import torch

from flowlm.data.windows import sample_batch


def test_sample_batch_layout():
    # Stream = 0, 1, 2, ... so every token's value is its stream position.
    stream = torch.arange(10_000, dtype=torch.int32)
    k, window_len, budget = 4, 50, 200
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        context, p, canvas = sample_batch(stream, k, window_len, budget, g)
        length = context.shape[1] + k
        assert 0 <= p < k and (context.shape[1] - p) % k == 0  # prompt + whole canvases
        assert canvas.shape == (context.shape[0], k) and length <= window_len
        assert context.shape[0] == max(1, budget // length)
        # Each row is one contiguous slice: the canvas continues the context.
        row = torch.cat([context, canvas], dim=1)
        assert torch.equal(row - row[:, :1], torch.arange(length).expand_as(row))
