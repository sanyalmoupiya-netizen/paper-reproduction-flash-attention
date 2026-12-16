# FlashAttention: Fast and Memory-Efficient Exact Attention

Educational PyTorch reference for the tiled online-softmax algorithm from Dao et al.

**Paper:** Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022.  
https://arxiv.org/abs/2205.14135

## Research question
How can exact softmax attention be computed with less high-bandwidth-memory traffic by tiling Q, K and V and maintaining online softmax statistics?

## Mathematics
For scores (s_j=qk_j^T/\sqrt{d}), maintain a running maximum (m), denominator (l=\sum_j e^{s_j-m}), and weighted-value accumulator (u=\sum_j e^{s_j-m}v_j). When a new score block arrives, update:
- (m'=\max(m, m_b))
- (\alpha=e^{m-m'})
- (l'=\alpha l+\sum_j e^{s_j-m'})
- (u'=\alpha u+\sum_j e^{s_j-m'}v_j)

The final output is (u/l). This is mathematically equivalent to dense softmax attention, up to floating-point effects.

## Repository status
- [x] Online-softmax blockwise PyTorch reference
- [x] Dense-attention numerical comparison tests
- [x] Causal attention test
- [x] Block-size, non-contiguous input and validation tests
- [ ] Fused CUDA/Triton kernel
- [ ] GPU IO/runtime benchmarks and paper-level reproduction report

## Setup and tests
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Reproduce correctness checks
The test suite compares `blockwise_attention` against PyTorch's `scaled_dot_product_attention` on deterministic random tensors, with multiple block sizes and causal masking. It also checks non-contiguous inputs and invalid arguments.

For a manual experiment:
```python
import torch
import torch.nn.functional as F
from src.attention import blockwise_attention

torch.manual_seed(0)
q = torch.randn(2, 4, 128, 64, device="cuda")
k = torch.randn_like(q)
v = torch.randn_like(q)
reference = F.scaled_dot_product_attention(q, k, v)
candidate = blockwise_attention(q, k, v, block_size=32)
print("max absolute error:", (reference - candidate).abs().max().item())
```

## Interpretation and limitations
This repository is an algorithmic reference. Python loops and separate PyTorch operations do not implement FlashAttention's fused GPU kernel, SRAM-aware scheduling, IO complexity guarantees, backward recomputation strategy, or claimed speedups. Do not report speedups or memory savings as paper results without implementing and benchmarking a fused kernel on documented hardware.

## Citation
Dao et al. (2022), NeurIPS. https://arxiv.org/abs/2205.14135
