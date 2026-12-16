"""Readable blockwise exact attention reference (PyTorch).

This demonstrates the online-softmax recurrence behind FlashAttention.
It is not a fused CUDA kernel and does not reproduce the paper's IO performance.
Input layout: [batch, heads, sequence, head_dim].
"""
from __future__ import annotations

import math
import torch


def blockwise_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        block_size: int = 128,
                        causal: bool = False) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k and v must have shape [B, H, N, D]")
    if q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3]:
        raise ValueError("incompatible batch/head/sequence dimensions")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("query and key head dimensions must match")
    if q.device != k.device or k.device != v.device:
        raise ValueError("q, k and v must be on the same device")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        raise ValueError("query and key sequences must be non-empty")
    if causal and q.shape[-2] != k.shape[-2]:
        raise ValueError("causal mode currently requires equal query/key lengths")

    batch, heads, q_len, dim = q.shape
    k_len = k.shape[-2]
    scale = 1.0 / math.sqrt(dim)
    outputs = []

    for q_start in range(0, q_len, block_size):
        q_block = q[:, :, q_start:q_start + block_size, :]
        qn = q_block.shape[-2]
        m = torch.full((batch, heads, qn, 1), -torch.inf,
                       device=q.device, dtype=torch.float32)
        l = torch.zeros((batch, heads, qn, 1),
                        device=q.device, dtype=torch.float32)
        acc = torch.zeros((batch, heads, qn, v.shape[-1]),
                          device=q.device, dtype=torch.float32)

        for k_start in range(0, k_len, block_size):
            k_block = k[:, :, k_start:k_start + block_size, :]
            v_block = v[:, :, k_start:k_start + block_size, :]
            scores = torch.matmul(
                q_block.float(), k_block.float().transpose(-2, -1)
            ) * scale

            if causal:
                qi = torch.arange(q_start, q_start + qn, device=q.device)[:, None]
                kj = torch.arange(
                    k_start, k_start + k_block.shape[-2], device=q.device
                )[None, :]
                scores = scores.masked_fill(
                    kj[None, None, :, :] > qi[None, None, :, :], -torch.inf
                )

            block_max = scores.max(dim=-1, keepdim=True).values
            new_m = torch.maximum(m, block_max)
            old_scale = torch.exp(m - new_m)
            probs = torch.exp(scores - new_m)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)

            l = old_scale * l + probs.sum(dim=-1, keepdim=True)
            acc = old_scale * acc + torch.matmul(probs, v_block.float())
            m = new_m

        outputs.append(
            (acc / l.clamp_min(torch.finfo(acc.dtype).tiny)).to(q.dtype)
        )

    return torch.cat(outputs, dim=-2)
