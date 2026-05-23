"""
This script performs a systematic ablation study comparing various classical machine 
learning models (Logistic Regression, SVM, Random Forest) against a Quantum Kernel 
approach (QSVC) for text classification. It evaluates performance across different 
NLP encoders, training set sizes, and random seeds, using PCA for dimensionality 
reduction and a FidelityQuantumKernel for quantum-enhanced classification. 
It also includes caching to optimize the computationally expensive quantum 
kernel matrix calculation.
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm

# Scikit-learn dependencies for classical baselines and preprocessing
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Qiskit dependencies for quantum machine learning
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

#EXPERIMENTAL CONFIGURATION
# Define the parameters for the ablation study
ENCODERS = ["MiniLM", "BERT", "MPNet"]
TRAIN_SIZES = [20, 50, 100]  
SEEDS = [42, 123, 777]       
K_DIMENSIONS = 8            

# Limit OpenMP threads to 1 to avoid CPU oversubscription during quantum simulation
os.environ["OMP_NUM_THREADS"] = "1"

def run_reuploading_diagnostic():
    results = []
    
    # Load the target labels for the dataset
    print("Loading labels...")
    y_train_full = np.load("data_embeddings/y_train.npy")
    y_test_full = np.load("data_embeddings/y_test.npy")
    
    for encoder in ENCODERS:
        print(f"\n{'='*42}\n Starting encoder ablation: {encoder} \n{'='*42}")
        
        # Load the pre-computed text embeddings for the current encoder
        X_train_full = np.load(f"data_embeddings/X_train_{encoder}.npy")
        X_test_full = np.load(f"data_embeddings/X_test_{encoder}.npy")
        
        for size in TRAIN_SIZES:
            for seed in SEEDS:
                print(f"\n > Execution: Size={size}, Seed={seed}")
                
                # Randomly sample the training data to match the current 'size' configuration
                # using the specified seed for reproducibility
                np.random.seed(seed)
                idx_train = np.random.choice(len(y_train_full), size, replace=False)
                X_train_subset = X_train_full[idx_train]
                y_train_subset = y_train_full[idx_train]
                
                # Keep a fixed test set of 200 samples for consistent evaluation
                X_test_subset = X_test_full[:200]
                y_test_subset = y_test_full[:200]
                
                #CLASSICAL BASELINES
                # Reduce dimensionality to match the number of available qubits (K_DIMENSIONS)
                pca = PCA(n_components=K_DIMENSIONS, random_state=seed)
                X_train_pca = pca.fit_transform(X_train_subset)
                X_test_pca = pca.transform(X_test_subset)
                
                # Scale features to the [0, pi] range, which is required for quantum angle encoding
                scaler = MinMaxScaler(feature_range=(0, np.pi))
                X_train_scaled = scaler.fit_transform(X_train_pca)
                X_test_scaled = scaler.transform(X_test_pca)
                
                # Dictionary to store the metrics for the current iteration
                row_result = {"Encoder": encoder, "Train_Size": size, "Seed": seed}
                
                # Train and evaluate classical machine learning models
                classical_models = [
                    ("LogReg", LogisticRegression()), 
                    ("Linear_SVM", SVC(kernel='linear')), 
                    ("RBF_SVM", SVC(kernel='rbf')), 
                    ("RandomForest", RandomForestClassifier())
                ]
                
                for name, clf in classical_models:
                    clf.fit(X_train_pca, y_train_subset)
                    row_result[f"Acc_{name}"] = accuracy_score(y_test_subset, clf.predict(X_test_pca))

                # OPTIMIZED QUANTUM KERNEL 
                # Initialize the Quantum Kernel using a ZZFeatureMap with 2 repetitions
                qkernel = FidelityQuantumKernel(feature_map=ZZFeatureMap(feature_dimension=K_DIMENSIONS, reps=2))
                
                # Generate a unique filename to cache the computed kernel matrix
                cache_name = f"cache_qkernel_{encoder}_{size}_{seed}.pkl"
                
                start_time = time.time()
                if os.path.exists(cache_name):
                    # Load the matrix from disk if it was already computed in a previous run
                    print("   - Matrix found on disk (Cache Hit!)")
                    matrix_train = joblib.load(cache_name)
                else:
                    # Compute the quantum kernel matrix row by row and display a progress bar
                    print("   - Computing new kernel matrix...")
                    n_train = len(X_train_scaled)
                    matrix_train = np.zeros((n_train, n_train))
                    for i in tqdm(range(n_train), desc="Kernel Matrix"):
                        matrix_train[i, :] = qkernel.evaluate(x_vec=X_train_scaled[i:i+1], y_vec=X_train_scaled)[0]
                    # Save the computed matrix to disk for future runs
                    joblib.dump(matrix_train, cache_name)
                
                # Train a Support Vector Machine using the precomputed quantum kernel matrix
                qsvm = SVC(kernel='precomputed')
                qsvm.fit(matrix_train, y_train_subset)
                
                # Evaluate the quantum kernel distance between the test set and training set
                matrix_test = qkernel.evaluate(x_vec=X_test_scaled, y_vec=X_train_scaled)
                
                # Generate predictions and record accuracy and execution time
                row_result["Acc_Quantum_Kernel"] = accuracy_score(y_test_subset, qsvm.predict(matrix_test))
                row_result["Time_Quantum_sec"] = time.time() - start_time
                
                results.append(row_result)
                
                # Save intermediate results to prevent data loss in case of interruption
                pd.DataFrame(results).to_csv("results_checkpoint.csv", index=False)

    # DATA AGGREGATION 
    # Save the final consolidated results once all iterations are complete
    pd.DataFrame(results).to_csv("results_final_full.csv", index=False)
    print("\nResults saved to results_final_full.csv")

if __name__ == "__main__":
    run_reuploading_diagnostic()