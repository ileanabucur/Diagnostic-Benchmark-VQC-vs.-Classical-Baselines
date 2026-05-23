"""
Stress-test to perform a comparative evaluation of two Variational Quantum Classifier (VQC) 
architectures. It reduces text embeddings via PCA, normalizes them, and trains/tests 
quantum models using different optimizers (COBYLA vs SPSA) to assess performance 
on the SST-2 sentiment analysis dataset.
"""

import numpy as np
from qiskit_algorithms.optimizers import COBYLA, SPSA 
from qiskit.circuit.library import zz_feature_map, efficient_su2
from qiskit_machine_learning.algorithms import VQC
from qiskit_aer.primitives import SamplerV2
from sklearn.decomposition import PCA
import os

def run_stress_test_2():
    EMBEDDING_TYPE = "MPNet" 
    FOLDER = "data_embeddings"
    N_COMPONENTS = 8        #qubits
    LIMIT = 300             
    
    # data loading
    try:
        X_train = np.load(os.path.join(FOLDER, f"X_train_{EMBEDDING_TYPE}.npy"))[:LIMIT]
        X_test = np.load(os.path.join(FOLDER, f"X_test_{EMBEDDING_TYPE}.npy"))[:LIMIT]
        y_train = np.load(os.path.join(FOLDER, "y_train.npy"))[:LIMIT]
        y_test = np.load(os.path.join(FOLDER, "y_test.npy"))[:LIMIT]
        print(f"--- Dataset caricato: {len(X_train)} esempi ---")
    except FileNotFoundError as e:
        print(f"Error: file non found: {e}")
        return

    #  PCA and variance
    pca = PCA(n_components=N_COMPONENTS)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    explained_var = np.sum(pca.explained_variance_ratio_)
    print(f"Information preserved after PCA (8 components): {explained_var * 100:.2f}%")

    # Normalization
    X_train_norm = (X_train_pca - X_train_pca.min()) / (X_train_pca.max() - X_train_pca.min() + 1e-9) * np.pi
    X_test_norm = (X_test_pca - X_test_pca.min()) / (X_test_pca.max() - X_test_pca.min() + 1e-9) * np.pi

    sampler = SamplerV2()
    
    variants = [
        {"name": "Deeper (reps=2, COBYLA)", "reps": 2, "optimizer": COBYLA(maxiter=100)},
        {"name": "SPSA_Optimizer (reps=1, SPSA)", "reps": 1, "optimizer": SPSA(maxiter=50)}
    ]
    
    for v in variants:
        print(f"\n---testing: {v['name']} ---")
        
        fm = zz_feature_map(feature_dimension=N_COMPONENTS, reps=1)
        ans = efficient_su2(num_qubits=N_COMPONENTS, reps=v['reps'], entanglement='full')
        
        vqc = VQC(feature_map=fm, ansatz=ans, optimizer=v['optimizer'], sampler=sampler)
        
        print("fitting execution...")
        vqc.fit(X_train_norm, y_train)
        
        score_train = vqc.score(X_train_norm, y_train)
        score_test = vqc.score(X_test_norm, y_test)
        
        print(f"Train Accuracy: {score_train:.4f}")
        print(f"Test Accuracy: {score_test:.4f}")

if __name__ == "__main__":
    run_stress_test_2()