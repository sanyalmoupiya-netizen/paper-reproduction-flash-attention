"""Fused Triton forward kernel for exact tiled softmax attention.

Input/output layout: contiguous [batch, heads, sequence, head_dim].
This is an educational forward-only implementation of FlashAttention's
online-softmax tiling strategy. It does not implement the paper's backward
kernel or claim to reproduce the paper's full performance results.
"""
from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover - depends on optional runtime
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = exc
else:
    _TRITON_IMPORT_ERROR = None


if triton is not None:
    @triton.jit
    def _flash_attention_forward(
        Q, K, V, O,
        N_CTX: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CAUSAL: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)

        q_base = Q + pid_bh * N_CTX * HEAD_DIM
        k_base = K + pid_bh * N_CTX * HEAD_DIM
        v_base = V + pid_bh * N_CTX * HEAD_DIM
        o_base = O + pid_bh * N_CTX * HEAD_DIM

        q_ptrs = q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        q = tl.load(
            q_ptrs,
            mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0,
        )

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        for start_n in range(0, N_CTX, BLOCK_N):
            cols = start_n + offs_n

            k_ptrs = k_base + cols[None, :] * HEAD_DIM + offs_d[:, None]
            k = tl.load(
                k_ptrs,
                mask=(cols[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
                other=0,
            )
            v_ptrs = v_base + cols[:, None] * HEAD_DIM + offs_d[None, :]
            v = tl.load(
                v_ptrs,
                mask=(cols[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
                other=0,
            )

            scores = tl.dot(q, k) * SCALE
            scores = tl.where(cols[None, :] < N_CTX, scores, float("-inf"))

            if CAUSAL:
                scores = tl.where(
                    cols[None, :] <= offs_m[:, None], scores, float("-inf")
                )

            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(p == p, p, 0.0)

            l_i = alpha * l_i + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_new

        out = acc / l_i[:, None]
        out_ptrs = o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        tl.store(
            out_ptrs,
            out,
            mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        )


def triton_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    block_m: int = 64,
    block_n: int = 64,
) -> torch.Tensor:
    """Compute exact tiled attention with a fused Triton forward kernel.

    Tensors must be CUDA, contiguous, same-shaped [B,H,N,D], and fp16/bf16.
    """
    if triton is None:
        raise ImportError(
            "Triton is required. In Colab run: pip install -U triton"
        ) from _TRITON_IMPORT_ERROR
    if not (q.ndim == k.ndim == v.ndim == 4):
        raise ValueError("q, k and v must have shape [B, H, N, D]")
    if q.shape != k.shape or k.shape != v.shape:
        raise ValueError("q, k and v must have identical shapes")
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise ValueError("q, k and v must be on the same CUDA device")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k and v must share fp16 or bf16 dtype")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k and v must be contiguous")
    if block_m < 16 or block_n < 16:
        raise ValueError("block_m and block_n must be at least 16")
    if block_m & (block_m - 1) or block_n & (block_n - 1):
        raise ValueError("block_m and block_n must be powers of two")

    batch, heads, seq_len, head_dim = q.shape
    if batch == 0 or heads == 0 or seq_len == 0 or head_dim == 0:
        raise ValueError("batch, heads, sequence length and head dimension must be non-zero")
    if head_dim < 16 or head_dim > 128:
        raise ValueError("this reference kernel supports 16 <= head_dim <= 128")

    out = torch.empty_like(q)
    _flash_attention_forward[(triton.cdiv(seq_len, block_m), batch * heads)](
        q, k, v, out,
        seq_len, head_dim, 1.0 / math.sqrt(head_dim),
        block_m, block_n, triton.next_power_of_2(head_dim), causal,
        num_warps=4,
    )
    return out
