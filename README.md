# FlashAttention: Fast and Memory-Efficient Exact Attention

Educational PyTorch reference implementation of the tiled online-softmax idea from Dao et al.

**Paper:** Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022.  
**Paper:** https://arxiv.org/abs/2205.14135

## Research question
How does blockwise attention reduce intermediate memory traffic while computing mathematically exact softmax attention?

## Repository status
- [x] Blockwise online-softmax reference implementation
- [ ] Correctness tests against dense attention across shapes and masks
- [ ] Runtime and peak-memory benchmark suite
- [ ] GPU kernel implementation / FlashAttention library comparison
- [ ] Reproduction report with hardware details

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
```

## Core implementation
`src/attention.py` processes key/value blocks while maintaining a running maximum, normalization sum and weighted-value accumulator. It avoids materializing the full sequence-by-sequence attention matrix.

## Reproduction protocol
Compare the reference implementation with PyTorch scaled-dot-product attention for identical Q, K and V. Verify numerical agreement first. Then benchmark several sequence lengths, head dimensions and block sizes, synchronizing CUDA around timing and recording peak allocated memory.

**Important:** This pure-PyTorch reference explains the algorithm; it is not a fused CUDA kernel and should not be expected to match the speed of the official implementation.

## Citation
Dao et al. (2022), NeurIPS. https://arxiv.org/abs/2205.14135
