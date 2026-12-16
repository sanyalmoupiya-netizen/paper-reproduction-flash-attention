import pytest
import torch
import torch.nn.functional as F

from src.attention import blockwise_attention


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_blockwise_matches_dense_attention(block_size):
    torch.manual_seed(0)
    q = torch.randn(2, 2, 9, 8)
    k = torch.randn(2, 2, 9, 8)
    v = torch.randn(2, 2, 9, 8)
    expected = F.scaled_dot_product_attention(q, k, v)
    actual = blockwise_attention(q, k, v, block_size=block_size)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_causal_attention_matches_dense_attention():
    torch.manual_seed(1)
    q = torch.randn(1, 1, 7, 8)
    k = torch.randn(1, 1, 7, 8)
    v = torch.randn(1, 1, 7, 8)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    actual = blockwise_attention(q, k, v, block_size=3, causal=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_non_contiguous_inputs():
    q = torch.randn(2, 2, 8, 16)[..., ::2]
    k = torch.randn(2, 2, 8, 16)[..., ::2]
    v = torch.randn(2, 2, 8, 16)
    expected = F.scaled_dot_product_attention(q, k, v)
    actual = blockwise_attention(q, k, v, block_size=3)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("block_size", [0, -1])
def test_invalid_block_size_raises(block_size):
    x = torch.randn(1, 1, 4, 8)
    with pytest.raises(ValueError):
        blockwise_attention(x, x, x, block_size=block_size)


def test_causal_unequal_lengths_rejected():
    q = torch.randn(1, 1, 3, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.randn(1, 1, 4, 8)
    with pytest.raises(ValueError):
        blockwise_attention(q, k, v, causal=True)
