import os
from pathlib import Path

# Cache Hugging Face models in the repository (.cache/huggingface) rather than ~/.cache.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".cache" / "huggingface"))

from sentence_transformers import SentenceTransformer
import numpy as np
from numpy.linalg import norm

def embed(sentences):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)
    return embeddings

def similarity(embed1, embed2):
    A = np.array(embed1)
    B = np.array(embed2)
    cosine = np.dot(A, B) / (norm(A) * norm(B))
    return cosine

