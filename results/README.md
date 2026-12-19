# Benchmark artifacts

These measurements were captured from the executed Colab notebook on an NVIDIA Tesla T4.

- `benchmark.csv` contains per-sequence-length latency, peak allocated memory, and maximum absolute error against the forced PyTorch math SDPA backend.
- `environment.json` records the GPU, PyTorch/CUDA/Triton versions, tensor dtype and shape, and warm-up/repeat counts.

To regenerate on a CUDA machine:

```bash
python benchmarks/benchmark.py --lengths 128 256 512 1024 --repeats 30 --warmup 10
```

The generated files should be committed together. Results are hardware-specific; do not compare them to paper-reported speedups as though they were measured under the same setup.
