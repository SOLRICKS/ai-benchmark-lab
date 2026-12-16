# CUDA attention — preliminary measurement (10,000 operations per arm)

- [Per-arm measured results](trials.csv)
- [Protocol, software versions, source hash, summaries and numerical validation](evidence.json)
- `baseline-output.npy` and `candidate-output.npy`: one actual output per variant; each of the three repeats has the same file hash within its variant.

These files are a privacy-filtered extract of the original run, not the complete raw archive. The original source SHA-256 matches [`benchmark_lab/native.py` at v0.2.0](https://github.com/SOLRICKS/ai-benchmark-lab/blob/89ebed7c873d4f374a0ecd94a9a6e19d1c922217/benchmark_lab/native.py). These measurements predate the v0.2.1 timing protocol. Hardware reproducibility and board-level energy limitations are documented in [evidence.json](evidence.json).

Use the [v0.2.0 source and protocol](https://github.com/SOLRICKS/ai-benchmark-lab/tree/89ebed7c873d4f374a0ecd94a9a6e19d1c922217) to repeat the original experiment. Results may differ.
