import torch

from flowlm.models.decode import nearest_tokens


def test_nearest_tokens_uses_l2_not_dot_product():
    table = torch.tensor([[1.0, 0.0], [10.0, 0.0], [0.0, 1.0]])
    x = torch.tensor([[1.1, 0.0], [0.1, 0.9], [9.0, 0.5]])
    # Row 0 is nearest to [1.1, 0]; a dot product would pick the large row 1.
    assert nearest_tokens(x, table).tolist() == [0, 2, 1]
