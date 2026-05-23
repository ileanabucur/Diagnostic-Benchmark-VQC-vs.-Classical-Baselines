"""
This script implements a Quantum Support Vector Machine (QSVC) prototype.
It reduces the dimensionality of text embeddings using PCA, maps the data 
into a quantum Hilbert space using a ZZFeatureMap (with data re-uploading), 
and classifies the data using a Support Vector Machine with a FidelityQuantumKernel.
This approach leverages quantum-enhanced feature mapping to identify 
non-linear patterns in NLP data.
"""

import numpy as np
import os
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

# Qiskit 1.0+ imports
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# CONFIGURATION
EMBEDDING_TYPE = "BERT"   # Choose between BERT, MiniLM, or MPNet
FOLDER = "data_embeddings" # Directory containing the pre-processed .npy files
LIMIT = 200              # Number of samples to process for this test run
N_COMPONENTS = 8         # Number of PCA components (must match the number of qubits)

# 1. DATA LOADING
print(f"Loading {EMBEDDING_TYPE} dataset...")
try:
    X_train = np.load(os.path.join(FOLDER, f"X_train_{EMBEDDING_TYPE}.npy"))[:LIMIT]
    X_test = np.load(os.path.join(FOLDER, f"X_test_{EMBEDDING_TYPE}.npy"))[:LIMIT]
    y_train = np.load(os.path.join(FOLDER, "y_train.npy"))[:LIMIT]
    y_test = np.load(os.path.join(FOLDER, "y_test.npy"))[:LIMIT]
    print(f"--- Dataset loaded: {len(X_train)} training samples, {len(X_test)} test samples ---")
except FileNotFoundError as e:
    print(f"Error: File not found: {e}")
    exit()

# 2. DIMENSIONALITY REDUCTION (PCA)
print(f"Running PCA to reduce features to {N_COMPONENTS}...")
pca = PCA(n_components=N_COMPONENTS)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Calculate and report the information variance preserved by the reduction
explained_var = np.sum(pca.explained_variance_ratio_)
print(f"Information preserved by PCA: {explained_var * 100:.2f}%")

# 3. ANGLE NORMALIZATION [-pi, pi]
print("Normalizing data for quantum circuit encoding...")
# Data must be scaled to the interval [-pi, pi] to act as rotation angles for qubits
scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
X_train_norm = scaler.fit_transform(X_train_pca)
X_test_norm = scaler.transform(X_test_pca)

# 4. QUANTUM FEATURE MAPPING
print("Configuring the circuit (ZZFeatureMap with Data Re-uploading)...")
# reps=2 increases the complexity of the feature map (data re-uploading technique)
feature_map = ZZFeatureMap(feature_dimension=N_COMPONENTS, reps=2, entanglement='linear')

print("Initializing the Fidelity Quantum Kernel...")
qkernel = FidelityQuantumKernel(feature_map=feature_map)

# 5. QUANTUM SVM TRAINING
print("Training the Quantum SVM...")
# The kernel matrix is computed on-the-fly by the FidelityQuantumKernel
qsvm = SVC(kernel=qkernel.evaluate)
qsvm.fit(X_train_norm, y_train)

# 6. EVALUATION
print("Evaluating on the Test Set...")
y_pred = qsvm.predict(X_test_norm)
accuracy = accuracy_score(y_test, y_pred)

print("-" * 50)
print(f"FINAL RESULT: Quantum Kernel SVM Accuracy: {accuracy * 100:.2f}%")
print("-" * 50)