# Diagnostic Benchmark: VQC vs. Classical Baselines

This repository contains the benchmarking suite to assess whether Variational Quantum Classifiers (VQCs) can effectively exploit the semantic signal remaining in sentence embeddings after PCA-based dimensionality reduction, using classical machine learning models as identical-input controls.
## Methodology
1. **Encoders**: `MiniLM`, `BERT`, `MPNet`
2. **Data Scaling**: Training sets $N \in \{20, 50, 100\}$
3. **Quantum Map**: PCA dimensionality reduction ($K=8$) followed by non-linear `ZZFeatureMap` representation.

## Structure
- `src/vqc_benchmark.py`: Main benchmarking script with auto-caching.
- `src/visualize_results.py`: Analytics and plotting module.
- `data_embeddings/`: Put your `.npy` target and feature arrays here.

## Requirements
To run the project, ensure you have **Python 3.10+** installed. You can install the necessary dependencies using `pip`:

```bash
pip install numpy pandas scikit-learn sentence-transformers datasets qiskit qiskit-machine-learning qiskit-aer joblib tqdm