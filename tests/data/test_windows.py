import torch

from flowlm.data.windows import canvas_targets, num_canvases, sample_windows


def test_canvases_tile_the_window_after_the_prompt():
    # Stream = 0, 1, 2, ... so every token's value is its stream position.
    k, window_len = 4, 23
    stream = torch.arange(1000, dtype=torch.int32)
    tokens, p = sample_windows(
        stream, 8, window_len, k, torch.Generator().manual_seed(0)
    )
    emb = torch.nn.Embedding(1000, 3)
    x1 = canvas_targets(emb, tokens, p, k)

    n = num_canvases(window_len, k)
    assert x1.shape == (8, n, k, 3)
    for b in range(8):
        # Windows are contiguous stream slices.
        assert torch.equal(tokens[b], tokens[b, 0] + torch.arange(window_len))
        for j in range(n):
            # Canvas j is exactly the K tokens after the prompt and earlier canvases.
            pos = p[b] + j * k + torch.arange(k)
            assert torch.equal(x1[b, j], emb.weight[tokens[b, pos]])
        # The last canvas fits inside the window.
        assert p[b] + n * k <= window_len
