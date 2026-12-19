import pytest
import torch
import torch.nn.functional as F

triton = pytest.importorskip("triton")
from src.triton_attention import triton_flash_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("seq_len", [127, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_triton_matches_sdpa(seq_len, causal):
    torch.manual_seed(7)
    q = torch.randn(1, 2, seq_len, 64, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    actual = triton_flash_attention(q, k, v, causal=causal)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_triton_handles_non_multiple_block_size():
    torch.manual_seed(11)
    q = torch.randn(2, 1, 73, 32, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    expected = F.scaled_dot_product_attention(q, k, v)
    actual = triton_flash_attention(q, k, v, block_m=32, block_n=32)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_triton_rejects_cpu_inputs():
    x = torch.randn(1, 1, 8, 16)
    with pytest.raises(ValueError, match="CUDA"):
        triton_flash_attention(x, x, x)


@pytest.mark.parametrize("kwargs", [{"block_m": 48}, {"block_n": 8}])
def test_triton_rejects_unsupported_tile_sizes(kwargs):
    x = torch.randn(1, 1, 32, 32)
    with pytest.raises(ValueError):
        triton_flash_attention(x.cuda() if torch.cuda.is_available() else x, x.cuda() if torch.cuda.is_available() else x, x.cuda() if torch.cuda.is_available() else x, **kwargs)
