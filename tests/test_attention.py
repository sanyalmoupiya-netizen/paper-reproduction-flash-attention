import torch
import torch.nn.functional as F
from src.attention import blockwise_attention


def test_blockwise_matches_dense_attention():
    torch.manual_seed(0)
    q = torch.randn(2, 2, 9, 8)
    k = torch.randn(2, 2, 9, 8)
    v = torch.randn(2, 2, 9, 8)
    expected = F.scaled_dot_product_attention(q, k, v)
    actual = blockwise_attention(q, k, v, block_size=4)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_causal_attention_matches_dense_attention():
    torch.manual_seed(1)
    q = torch.randn(1, 1, 7, 8)
    k = torch.randn(1, 1, 7, 8)
    v = torch.randn(1, 1, 7, 8)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    actual = blockwise_attention(q, k, v, block_size=3, causal=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
