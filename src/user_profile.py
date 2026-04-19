import pandas as pd
import numpy as np
import os

DATA_PATH = "data/processed/clean_data.csv"
EMBEDDING_PATH = "models/embeddings.npy"
USER_EMB_PATH = "models/user_embeddings.npy"

def build_user_profiles():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    print("Loading post embeddings...")
    post_embeddings = np.load(EMBEDDING_PATH)

    print("Filtering liked posts...")
    liked_df = df[df["liked"] == 1]

    print("Grouping by user...")
    user_groups = liked_df.groupby("user_id")

    user_embeddings = {}
    user_ids = []

    for user_id, group in user_groups:
        indices = group.index.tolist()

        user_vecs = post_embeddings[indices]

        # Average embedding
        user_embedding = np.mean(user_vecs, axis=0)

        user_embeddings[user_id] = user_embedding
        user_ids.append(user_id)

    print("Saving user embeddings...")
    os.makedirs("models", exist_ok=True)

    np.save(USER_EMB_PATH, user_embeddings)

    print(" User profiles created")
    print(f"Total users: {len(user_embeddings)}")

if __name__ == "__main__":
    build_user_profiles()