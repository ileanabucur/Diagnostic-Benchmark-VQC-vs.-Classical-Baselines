import os
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

def extract_and_save():
    # Load the SST-2 dataset from Hugging Face
    dataset = load_dataset("stanfordnlp/sst2")
    
    # Extract a subset of sentences and labels for training and validation
    sentences_train = dataset['train']['sentence'][:1000]
    y_train = np.array(dataset['train']['label'][:1000])
    
    sentences_test = dataset['validation']['sentence'][:500]
    y_test = np.array(dataset['validation']['label'][:500])
    
    # Create the target directory if it does not exist
    os.makedirs("data_embeddings", exist_ok=True)
    
    # Save the target labels as binary files for fast loading later
    np.save("data_embeddings/y_train.npy", y_train)
    np.save("data_embeddings/y_test.npy", y_test)

    # Define the dictionary of pre-trained language models to be used for embedding
    models = {
        "BERT": "sentence-transformers/bert-base-nli-mean-tokens",
        "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
        "MPNet": "sentence-transformers/all-mpnet-base-v2"
    }
    
    # Iterate through the model list to generate and save embeddings
    for name, path in models.items():
        print(f"Extracting embeddings using {name}...")
        embedder = SentenceTransformer(path)
        
        # Convert text into numerical vector embeddings
        X_train = embedder.encode(sentences_train, show_progress_bar=True)
        X_test = embedder.encode(sentences_test, show_progress_bar=True)
        
        # Save the generated embedding matrices to the specified folder
        np.save(f"data_embeddings/X_train_{name}.npy", X_train)
        np.save(f"data_embeddings/X_test_{name}.npy", X_test)
        
    print("Extraction completed; files saved in 'data_embeddings/'.")

if __name__ == "__main__":
    extract_and_save()