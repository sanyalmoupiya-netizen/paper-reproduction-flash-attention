# FlashAttention — Algorithmic Reproduction

[![Tests](https://github.com/sanyalmoupiya-netizen/paper-reproduction-flash-attention/actions/workflows/tests.yml/badge.svg)](https://github.com/sanyalmoupiya-netizen/paper-reproduction-flash-attention/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](https://pytorch.org/)

A focused implementation of the **online-softmax and tiled-attention algorithm** from FlashAttention. The repository contains a readable PyTorch reference, a fused Triton forward kernel, numerical checks against PyTorch SDPA, and a GPU benchmark with committed measurements.

> **Scope and honesty:** This is an algorithmic reproduction of the forward attention strategy, not a complete reproduction of the original paper. The custom Triton kernel is forward-only; the paper's custom backward pass, complete hardware-specific evaluation, and published speedup claims are not reproduced.

## Paper

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré.  
**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.** NeurIPS 2022.

- [Paper (arXiv)](https://arxiv.org/abs/2205.14135)
- [Official implementation](https://github.com/Dao-AILab/flash-attention)

## At a glance

- Implemented tiled exact attention with the numerically stable online-softmax recurrence.
- Built a readable PyTorch reference and a fused Triton GPU forward kernel.
- Checked Triton output against PyTorch SDPA for causal and non-causal attention at sequence lengths 127, 256, and 513.
- Measured latency, peak allocated memory, and maximum absolute error for sequence lengths 128, 256, 512, and 1024 on an NVIDIA Tesla T4.
- Committed the raw benchmark table and environment metadata under `results/`.

## Algorithm

Dense scaled dot-product attention is

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V.
\]

Materialising the score and probability matrices requires quadratic intermediate storage in sequence length. FlashAttention processes key/value tiles and maintains per-query-row running statistics:

- (m): running maximum of the scores,
- (ell): running normalisation sum,
- (u): running weighted-value accumulator.

For a new score tile with maximum (m_b), update:

\[
m' = \max(m,m_b), \qquad \alpha = e^{m-m'},
\]
\[
\ell' = \alpha\ell + \sum_j e^{s_j-m'},
\]
\[
u' = \alpha u + \sum_j e^{s_j-m'}v_j.
\]

After all key/value tiles have been processed, the output is (u/\ell). The recurrence is mathematically equivalent to dense softmax attention, subject to floating-point rounding.

The IO-awareness insight is to avoid materialising the full attention matrix in high-bandwidth memory and instead reuse small tiles while updating the online statistics.

## Measured results

<text>Measurements from the committed Google Colab run.</text>

**Environment:** NVIDIA Tesla T4 · PyTorch 2.14.1+cu130 · CUDA 13.0 · Triton 3.8.0 · FP16 · batch 1 · 4 heads · head dimension 64 · 10 warm-up iterations · 30 timed iterations · non-causal attention.

### Latency (milliseconds; lower is better)

| Sequence length | PyTorch blockwise reference | PyTorch SDPA (math) | Triton fused forward |
|---:|---:|---:|---:|
| 128 | 2.2975 | 0.3174 | **0.1345** |
| 256 | 7.0959 | 0.3133 | **0.2534** |
| 512 | 35.0745 | **0.4162** | 0.7746 |
| 1024 | 103.9079 | **1.3658** | 2.4368 |

### Peak allocated memory (MB; lower is better)

| Sequence length | PyTorch blockwise reference | PyTorch SDPA (math) | Triton fused forward |
|---:|---:|---:|---:|
| 128 | 8.85 | 9.50 | **8.50** |
| 256 | 9.22 | 12.00 | **8.88** |
| 512 | 10.07 | 20.38 | **9.62** |
| 1024 | 11.82 | 50.63 | **11.12** |

### What the measurements say

- On this T4 run, the Triton kernel had lower measured latency than the forced math SDPA backend at sequence lengths 128 and 256.
- At 512 and 1024, the math SDPA backend was faster. This small forward kernel is not universally faster; launch overhead, tile configuration, hardware and sequence length matter.
- Triton used less peak allocated memory than the math SDPA baseline at every measured length. At length 1024, the recorded values were 11.12 MB versus 50.63 MB.
- The maximum absolute error of Triton output versus math SDPA was between (1.22\times10^{-4}) and (4.89\times10^{-4}) across the recorded benchmark cases.
- These are measurements of this implementation and runtime, not the speedups reported in the FlashAttention paper.

Raw data: [`results/benchmark.csv`](results/benchmark.csv) · Environment: [`results/environment.json`](results/environment.json) · Executed notebook: [Google Colab notebook](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-flash-attention/blob/main/notebooks/flashattention_reproduction.ipynb).

## Repository structure

```text
.
├── .github/workflows/tests.yml
├── benchmarks/
│   └── benchmark.py
├── notebooks/
│   └── flashattention_reproduction.ipynb
├── results/
│   ├── benchmark.csv
│   ├── environment.json
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── attention.py
│   └── triton_attention.py
├── tests/
│   ├── test_attention.py
│   └── test_triton_attention.py
├── .gitignore
├── README.md
└── requirements.txt
```

| File | Responsibility |
|---|---|
| `src/attention.py` | Readable blockwise PyTorch implementation of online softmax |
| `src/triton_attention.py` | Fused Triton forward kernel and input validation |
| `tests/test_attention.py` | Dense-equivalence, causal masking, layout and validation tests |
| `tests/test_triton_attention.py` | CUDA/Triton numerical-equivalence tests |
| `benchmarks/benchmark.py` | Latency, peak memory and numerical-error measurements |
| `notebooks/flashattention_reproduction.ipynb` | Executed end-to-end Colab workflow |
| `results/` | Committed measurements and environment metadata |

## Reproduce

### Google Colab

1. Open the [Colab notebook](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-flash-attention/blob/main/notebooks/flashattention_reproduction.ipynb).
2. Select **Runtime → Change runtime type → GPU**.
3. Run the notebook from top to bottom. It installs dependencies, runs the test suite, checks numerical equivalence, benchmarks the implementations and plots the measurements.

### Local setup

Python 3.11 or later is recommended.

```bash
git clone https://github.com/sanyalmoupiya-netizen/paper-reproduction-flash-attention.git
cd paper-reproduction-flash-attention

python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

The PyTorch reference tests can run on CPU. The Triton kernel and benchmark require a supported NVIDIA CUDA environment.

## Tests and validation

The test suite compares the PyTorch reference and Triton kernel with `torch.nn.functional.scaled_dot_product_attention`. Coverage includes standard and causal attention, irregular sequence lengths, non-contiguous reference inputs, and invalid configurations.

The GitHub Actions workflow runs on a CPU runner. CUDA-specific tests are skipped when a GPU is unavailable, so the green CI badge is not a substitute for the separate GPU checks recorded in the Colab notebook.

The executed notebook recorded these Triton-vs-SDPA maximum absolute errors:

| Sequence length | Non-causal | Causal |
|---:|---:|---:|
| 127 | 0.000244141 | 0.000488281 |
| 256 | 0.000122070 | 0.000244141 |
| 513 | 0.000122070 | 0.000244141 |

All six notebook comparisons passed the configured `torch.testing.assert_close(atol=2e-2, rtol=2e-2)` check.

## Benchmarking

To rerun the benchmark on a CUDA GPU:

```bash
python benchmarks/benchmark.py --lengths 128 256 512 1024 --repeats 30 --warmup 10
```

It writes:

- `results/benchmark.csv`: latency, peak PyTorch-allocated memory and maximum absolute error against math SDPA.
- `results/environment.json`: GPU and software versions, dtype, tensor dimensions and iteration settings.

The benchmark forces PyTorch's math SDPA backend so the baseline does not silently dispatch to PyTorch's own fused FlashAttention implementation. Peak allocated memory is measured through PyTorch's CUDA allocator; it is not a direct measurement of HBM traffic.

## Limitations and next steps

- The custom Triton kernel implements forward attention only; no custom backward pass or gradient validation is included.
- The benchmark covers a small set of sequence lengths and one T4 GPU configuration.
- Tile sizes and launch configuration have not been systematically tuned across GPU architectures.
- The project does not reproduce the paper's complete experiment suite or claim its published speedups.

Natural next steps are a backward kernel with recomputation, gradient comparisons against PyTorch, broader head dimensions and batch sizes, tile-size sweeps, and evaluation on additional GPU architectures.

## Interview walkthrough

A clear way to explain the project:

1. **Problem:** Dense attention materialises an (N \times N) score/probability matrix, creating quadratic intermediate storage and memory traffic.
2. **Insight:** Online softmax combines attention over key/value tiles using a running maximum, normalisation sum and weighted-value accumulator.
3. **Implementation:** I built a readable PyTorch reference first, then implemented the forward computation as a fused Triton kernel.
4. **Correctness:** I compared causal and non-causal outputs against PyTorch SDPA, including irregular sequence lengths, and recorded the maximum absolute error.
5. **Evaluation:** I benchmarked against the forced math SDPA backend on a Tesla T4. The Triton kernel was faster for the two shorter tested lengths but slower for the two longer ones, while using less peak allocated memory in all four cases.
6. **Limitations:** The current implementation is forward-only and the experiments are not a full reproduction of the paper.

## Citation

```bibtex
@inproceedings{dao2022flashattention,
  title     = {FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness},
  author    = {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}
```
