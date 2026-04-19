import pandas as pd
import numpy as np
import os
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/processed/clean_data.csv"

def generate_embeddings():
    df = pd.read_csv(DATA_PATH)

    # ✅ KEEP UNIQUE POSTS (CRITICAL)
    df = df.drop_duplicates(subset=["post_id"]).reset_index(drop=True)

    model = SentenceTransformer('all-MiniLM-L6-v2')

    captions = df["caption"].tolist()
    embeddings = model.encode(captions, show_progress_bar=True)

    os.makedirs("models", exist_ok=True)

    np.save("models/embeddings.npy", embeddings)

    # ✅ SAVE MAPPING FILE (IMPORTANT)
    df.to_csv("models/post_mapping.csv", index=False)

    print("✅ Embeddings + mapping saved")
    print("Shape:", embeddings.shape)

if __name__ == "__main__":
    generate_embeddings()