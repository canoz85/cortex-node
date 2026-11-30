import time
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(v1, v2):
    """Compute the cosine similarity between two vectors using numpy."""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def main():
    # Model name to be loaded
    model_name = 'cisco-ai/SecureBERT2.0-biencoder'
    
    # Input texts for embedding generation
    texts = [
        'TLS 1.3 forward secrecy',
        'Ephemeral Diffie-Hellman key exchange',
        'How to cook pasta'
    ]

    # Time the model loading process
    start_load = time.perf_counter()
    model = SentenceTransformer(model_name, local_files_only=True)
    end_load = time.perf_counter()
    load_time = end_load - start_load

    # Time the embedding generation process
    start_encode = time.perf_counter()
    embeddings = model.encode(texts, convert_to_numpy=True)
    end_encode = time.perf_counter()
    encode_time = end_encode - start_encode

    # Retrieve embedding dimensions
    dimensions = embeddings.shape[1]

    # Calculate cosine similarity between the first text and the others
    sim_0_1 = cosine_similarity(embeddings[0], embeddings[1])
    sim_0_2 = cosine_similarity(embeddings[0], embeddings[2])

    # Print the required metrics and results
    print(f"Model device: {model.device}")
    print(f"Model loading time: {load_time:.4f} seconds")
    print(f"Embedding generation time: {encode_time:.4f} seconds")
    print(f"Embedding dimensions: {dimensions}")
    print(f"Cosine similarity (Text 0 vs Text 1): {sim_0_1:.4f}")
    print(f"Cosine similarity (Text 0 vs Text 2): {sim_0_2:.4f}")

if __name__ == "__main__":
    main()
