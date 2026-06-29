import json
import numpy as np
import os

store = []

def load_embeddings():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    path = os.path.join(base_dir, "embeddings.json")

    with open(path, "r") as f:
        data = json.load(f)

    for item in data:
        store.append({
            "chunk": item["chunk"],
            "embedding": item["embedding"]
        })

    print(f"Loaded {len(store)} chunks from embeddings.json")

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search(query_embedding: list[float], top_k: int = 2) -> list[str]:
    results = []
    for item in store:
        score = cosine_similarity(query_embedding, item["embedding"])
        results.append((score, item["chunk"]))

    results.sort(reverse=True)
    return [chunk for _, chunk in results[:top_k]]