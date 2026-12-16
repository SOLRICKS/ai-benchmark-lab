# CUDA attention — preliminary measurement (10,000 operations per arm)

- [Per-arm measured results](trials.csv)
- [Protocol, software versions, source hash, summaries and numerical validation](evidence.json)
- `baseline-output.npy` and `candidate-output.npy`: one actual output per variant; each of the three repeats has the same file hash within its variant.

These files are a privacy-filtered extract of the original run, not the complete raw archive. The original source SHA-256 matches `benchmark_lab/native.py` in v0.2.0. GPU model, capacity, unique device identifier, and machine-local information are intentionally omitted from the public extract. This limits exact hardware reproducibility. The raw archive remains local. Pre-existing device memory use and short candidate sampling windows make board-level energy claims unsuitable for publication.

Use the protocol in the repository README to repeat the test on your own hardware. Results may differ.
