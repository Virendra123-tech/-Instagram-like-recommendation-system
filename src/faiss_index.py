import numpy as np
import faiss
import os

EMBEDDING_PATH = "models/embeddings.npy"
INDEX_PATH = "models/faiss_index.bin"

def build_faiss_index():
    print("Loading embeddings...")
    embeddings = np.load(EMBEDDING_PATH)

    print("Converting to float32...")
    embeddings = embeddings.astype("float32")

    dim = embeddings.shape[1]

    print("Creating FAISS index...")
    index = faiss.IndexFlatL2(dim)

    print("Adding embeddings to index...")
    index.add(embeddings)

    print("Saving index...")
    os.makedirs("models", exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    print(" FAISS index built successfully")
    print("Total vectors:", index.ntotal)

if __name__ == "__main__":
    build_faiss_index()