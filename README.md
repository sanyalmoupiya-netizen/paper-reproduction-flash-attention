# FlashAttention: Fast and Memory-Efficient Exact Attention

An educational reproduction of the core ideas in Dao et al. (NeurIPS 2022): tiled exact attention and the online-softmax recurrence, with a readable PyTorch reference and a fused Triton forward kernel.

**Paper:** Tri Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022).  
https://arxiv.org/abs/2205.14135

## Research question

Can exact softmax attention reduce high-bandwidth-memory (HBM) traffic by tiling query, key and value blocks and maintaining online softmax statistics instead of materialising the full attention matrix?

## Core mathematics

For a query row and a block of keys, let the scores be

\[
s_j = \frac{qk_j^T}{\sqrt{d}}.
\]

Maintain a running maximum \(m\), normalisation sum \(\ell\), and weighted-value accumulator \(u\). For a newly processed score block with maximum \(m_b\), update

\[
m' = \max(m,m_b), \qquad \alpha = e^{m-m'},
\]
\[
\ell' = \alpha\ell + \sum_j e^{s_j-m'},
\]
\[
u' = \alpha u + \sum_j e^{s_j-m'}v_j.
\]

The final output is \(u/\ell\). This online recurrence is algebraically equivalent to dense softmax attention, up to floating-point rounding.

## Google Colab notebook

Open the [Colab reproduction notebook](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-flash-attention/blob/main/notebooks/flashattention_reproduction.ipynb), select a GPU runtime, and run the cells from top to bottom. It installs dependencies, runs tests, checks numerical correctness, benchmarks the implementations, and plots the results.

## Repository contents

| Path | Purpose |
|---|---|
| `src/attention.py` | Readable blockwise PyTorch reference implementation |
| `src/triton_attention.py` | Fused Triton forward kernel using tiled online softmax |
| `tests/test_attention.py` | Dense-equivalence, causal, validation and layout tests |
| `tests/test_triton_attention.py` | CUDA/Triton numerical-equivalence tests |
| `benchmarks/benchmark.py` | Latency and peak allocated-memory comparison |
| `notebooks/flashattention_reproduction.ipynb` | End-to-end Google Colab workflow |

## Implementation scope

- [x] Online-softmax blockwise PyTorch reference
- [x] Dense-attention numerical comparison tests
- [x] Causal masking and irregular sequence-length tests
- [x] Input validation and non-contiguous reference-input test
- [x] Fused Triton forward kernel (fp16/bf16, head dimension up to 128)
- [x] Triton-vs-PyTorch SDPA correctness tests (run on CUDA)
- [x] Benchmark script for latency, peak allocated memory and numerical error
- [ ] Fused backward kernel with recomputation
- [ ] Multi-GPU / large-scale experiments
- [ ] Reproduction of the paper's full hardware-specific tables and speedups

**Scope note:** This is a focused algorithmic reproduction, not a complete reproduction of every experiment in the paper. The Triton kernel implements the forward online-softmax algorithm; it does not include the paper's custom backward pass or claim the same speedups as the authors' CUDA implementation.

## Run in Google Colab

1. Select **Runtime → Change runtime type → T4 GPU** (or another CUDA GPU).
2. Clone the repository and install dependencies:

```bash
!git clone https://github.com/sanyalmoupiya-netizen/paper-reproduction-flash-attention.git
%cd paper-reproduction-flash-attention
!pip install -r requirements.txt
```

3. Run the correctness tests:

```bash
!python -m pytest -q
```

4. Run the GPU benchmark:

```bash
!python benchmarks/benchmark.py --lengths 128 256 512 1024 --repeats 30
```

The benchmark writes `results/benchmark.csv`. It forces PyTorch's math SDPA backend as the dense baseline so that the baseline does not silently dispatch to PyTorch's own FlashAttention kernel. The blockwise PyTorch reference is also included for comparison.

## Local setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The Triton kernel and GPU benchmark require a supported NVIDIA CUDA environment. CPU-only runs execute the PyTorch reference tests and skip CUDA-specific tests.

## Interpreting results

- Numerical error should be small but not necessarily bit-identical because the implementations use different floating-point operation orders and reduced-precision matrix multiplications.
- The PyTorch blockwise implementation is a correctness-oriented reference, not a speed baseline.
- Runtime and memory results depend on GPU model, driver, CUDA, PyTorch, Triton, dtype, sequence length and warm-up.
- Peak allocated memory is measured by PyTorch's CUDA allocator; it is not a direct measurement of HBM traffic.
- Do not describe a measured speedup as a paper result. Report the hardware, software versions, dtype, shapes, warm-up and repeat count alongside measurements.

## Citation

```bibtex
@inproceedings{dao2022flashattention,
  title     = {FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness},
  author    = {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}
```

Paper: https://arxiv.org/abs/2205.14135  
Official implementation: https://github.com/Dao-AILab/flash-attention
