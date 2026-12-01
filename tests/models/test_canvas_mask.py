import torch

from flowlm.models.canvas_mask import canvas_mask


def _grid(rows: list[str]) -> torch.Tensor:
    return torch.tensor([[c == "x" for c in r.split()] for r in rows])


def test_mask_matches_hand_drawn_examples():
    # K=2, prompt of 1: P1 | C1a C1b | C2a C2b
    assert torch.equal(
        canvas_mask(1, 5, k=2, bidirectional=True),
        _grid(["x . . . .", "x x x . .", "x x x . .", "x x x x x", "x x x x x"]),
    )
    # K=2, prompt of 2 (causal prompt): P1 P2 | C1a C1b | C2a C2b
    assert torch.equal(
        canvas_mask(2, 6, k=2, bidirectional=True),
        _grid(
            [
                "x . . . . .",
                "x x . . . .",
                "x x x x . .",
                "x x x x . .",
                "x x x x x x",
                "x x x x x x",
            ]
        ),
    )
    # Switch off: plain causal.
    assert torch.equal(
        canvas_mask(2, 6, k=2, bidirectional=False), torch.ones(6, 6).tril().bool()
    )
