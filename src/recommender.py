import numpy as np
import pandas as pd
import faiss
import pickle
from sklearn.metrics.pairwise import cosine_similarity
#from reranker import apply_reranking
from src.reranker import apply_reranking

# Paths
INDEX_PATH = "models/faiss_index.bin"
USER_EMB_PATH = "models/user_embeddings.npy"
POST_MAP_PATH = "models/post_mapping.csv"
POST_EMB_PATH = "models/embeddings.npy"
MODEL_PATH = "models/ranker.pkl"
DATA_PATH = "data/processed/clean_data.csv"


def load_ranker():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def recommend(user_id, top_k=10):
    print(f"\n🔍 Generating recommendations for user: {user_id}")

    # -------------------------------
    # Load data
    # -------------------------------
    df_posts = pd.read_csv(POST_MAP_PATH)      # aligned with embeddings
    df_full = pd.read_csv(DATA_PATH)           # for seen filtering

    index = faiss.read_index(INDEX_PATH)
    user_embeddings = np.load(USER_EMB_PATH, allow_pickle=True).item()
    post_embeddings = np.load(POST_EMB_PATH)
    ranker = load_ranker()

    if user_id not in user_embeddings:
        print("❌ User not found!")
        return pd.DataFrame()

    user_vec = user_embeddings[user_id]

    # -------------------------------
    # STEP 1: Candidate Generation (FAISS)
    # -------------------------------
    query = np.array([user_vec]).astype("float32")
    distances, indices = index.search(query, top_k * 5)

    valid_indices = indices[0][indices[0] < len(df_posts)]

    candidate_df = df_posts.iloc[valid_indices].copy()

    # -------------------------------
    # STEP 2: Remove seen posts
    # -------------------------------
    seen_posts = df_full[df_full["user_id"] == user_id]["post_id"].unique()
    candidate_df = candidate_df[~candidate_df["post_id"].isin(seen_posts)]

    candidate_df = candidate_df.drop_duplicates(subset=["post_id"])

    # -------------------------------
    # STEP 3: Ranking (ML Model)
    # -------------------------------
    scored = []

    for idx in candidate_df.index:
        post_vec = post_embeddings[idx]

        sim = cosine_similarity([user_vec], [post_vec])[0][0]

        # features: similarity + dummy rating (can improve later)
        features = [sim, 4]

        score = ranker.predict_proba([features])[0][1]

        row = candidate_df.loc[idx]

        scored.append({
            "post_id": row["post_id"],
            "caption": row["caption"],
            "score": score
        })

    ranked_df = pd.DataFrame(scored)

    # -------------------------------
    # STEP 4: Re-Ranking (FINAL LAYER)
    # -------------------------------
    final_df = apply_reranking(ranked_df, top_k=top_k)

    return final_df[["post_id", "caption"]]


if __name__ == "__main__":
    recs = recommend(user_id=1, top_k=5)
    print("\n🎯 Final Recommendations:")
    print(recs)