"""
This script performs a comprehensive benchmarking diagnostic, comparing classical 
machine learning models (LogReg, SVM, MLP, RandomForest) against a Variational 
Quantum Classifier (VQC). It executes an ablation study across different NLP 
encoders, varying training set sizes, and multiple random seeds to ensure statistical 
robustness. The results are aggregated to provide mean accuracy and standard 
deviation for each configuration.
"""

import os
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Qiskit dependencies for quantum circuit construction and simulation
from qiskit.circuit.library import zz_feature_map, efficient_su2
from qiskit_algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms import VQC
from qiskit_aer.primitives import SamplerV2 as Sampler
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit import transpile
from qiskit_aer import AerSimulator

# CONFIGURATION FOR ABLATION STUDY 
ENCODERS = ["MiniLM", "BERT", "MPNet"]
TRAIN_SIZES = [20, 50, 100, 200]
SEEDS = [42, 123, 777, 1024, 2026] 
K_DIMENSIONS = 8 

def get_noise_model(error_rate=0.01):
    """Generates a simple depolarizing noise model for circuit simulation."""
    noise_model = NoiseModel()
    error_1q = depolarizing_error(error_rate, 1)
    error_2q = depolarizing_error(error_rate * 2, 2) 
    noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3', 'rx', 'ry', 'rz'])
    noise_model.add_all_qubit_quantum_error(error_2q, ['cx'])
    return noise_model

# Force single-thread execution to prevent resource contention
os.environ["OMP_NUM_THREADS"] = "1"

def run_diagnostic():
    results = []
    
    # Load labels for the dataset
    y_train_full = np.load("data_embeddings/y_train.npy")
    y_test_full = np.load("data_embeddings/y_test.npy")
    
    for encoder in ENCODERS:
        print(f"Starting ablation for encoder: {encoder}")
        
        # Load pre-computed embeddings for the current encoder
        X_train_full = np.load(f"data_embeddings/X_train_{encoder}.npy")
        X_test_full = np.load(f"data_embeddings/X_test_{encoder}.npy")
        
        for size in TRAIN_SIZES:
            for seed in SEEDS:
                print(f" > Execution: Size={size}, Seed={seed}")
                
                # Setup reproducibility and subset selection
                np.random.seed(seed)
                idx_train = np.random.choice(len(y_train_full), size, replace=False)
                X_train_subset = X_train_full[idx_train]
                y_train_subset = y_train_full[idx_train]
                
                # Use a fixed test set of 200 samples
                X_test_subset = X_test_full[:200]
                y_test_subset = y_test_full[:200]
                
                # Dimensionality reduction to match the quantum register size (K_DIMENSIONS)
                pca = PCA(n_components=K_DIMENSIONS, random_state=seed)
                X_train_pca = pca.fit_transform(X_train_subset)
                X_test_pca = pca.transform(X_test_subset)
                
                # Define classical benchmark models
                models_classical = {
                    "LogReg": LogisticRegression(random_state=seed, max_iter=1000),
                    "Linear_SVM": SVC(kernel='linear', random_state=seed),
                    "RBF_SVM": SVC(kernel='rbf', gamma='scale', random_state=seed),
                    "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=seed),
                    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed)
                }
                
                row_result = {
                    "Encoder": encoder,
                    "Train_Size": size,
                    "Seed": seed,
                    "K_Dim": K_DIMENSIONS
                }
                
                # Train and evaluate classical models
                for name, clf in models_classical.items():
                    clf.fit(X_train_pca, y_train_subset)
                    preds = clf.predict(X_test_pca)
                    row_result[f"Acc_{name}"] = accuracy_score(y_test_subset, preds)
                
                # QUANTUM CIRCUIT SETUP 
                entanglement_pattern = 'linear'
                ansatz_reps = 1
                
                # Define Feature Map and Ansatz
                f_map = zz_feature_map(feature_dimension=K_DIMENSIONS, reps=1)
                ans = efficient_su2(num_qubits=K_DIMENSIONS, reps=ansatz_reps, entanglement=entanglement_pattern)
                
                # Decompose circuits to ensure compatibility with backend instructions
                f_map = f_map.decompose()
                ans = ans.decompose()

                sampler = Sampler()
                
                # Initialize the Variational Quantum Classifier (VQC)
                vqc = VQC(
                    feature_map=f_map,
                    ansatz=ans,
                    optimizer=COBYLA(maxiter=30),
                    sampler=sampler
                )
                
                # Measure training time and evaluate quantum model
                start_time = time.time()
                vqc.fit(X_train_pca, y_train_subset)
                q_time = time.time() - start_time
                
                q_preds = vqc.predict(X_test_pca)
                row_result["Acc_VQC"] = accuracy_score(y_test_subset, q_preds)
                row_result["Time_VQC_sec"] = q_time
                
                results.append(row_result)
                
                # Save checkpoint after each iteration
                df_temp = pd.DataFrame(results)
                df_temp.to_csv("diagnostic_results_checkpoint.csv", index=False)

    # DATA AGGREGATION AND REPORTING 
    df = pd.DataFrame(results)
    summary = df.groupby(['Encoder', 'Train_Size']).agg({
        'Acc_LogReg': ['mean', 'std'],
        'Acc_Linear_SVM': ['mean', 'std'],
        'Acc_RBF_SVM': ['mean', 'std'],
        'Acc_MLP': ['mean', 'std'],
        'Acc_RandomForest': ['mean', 'std'],
        'Acc_VQC': ['mean', 'std'],
        'Time_VQC_sec': 'mean'
    }).reset_index()
    
    print("Final results (Mean and Standard Deviation):")
    print(summary)
    
    # Save full and summarized results
    df.to_csv("diagnostic_results_full.csv", index=False)
    summary.to_csv("diagnostic_results_summary.csv", index=False)
    print("\nBenchmark completed. Results saved in CSV.")

if __name__ == "__main__":
    run_diagnostic()