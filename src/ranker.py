import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = "data/processed/clean_data.csv"
POST_MAP_PATH = "models/post_mapping.csv"
POST_EMB_PATH = "models/embeddings.npy"
USER_EMB_PATH = "models/user_embeddings.npy"

MODEL_PATH = "models/ranker.pkl"


def train_ranker():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    post_df = pd.read_csv(POST_MAP_PATH)

    post_embeddings = np.load(POST_EMB_PATH)
    user_embeddings = np.load(USER_EMB_PATH, allow_pickle=True).item()

    print("Creating training data...")

    features = []
    labels = []

    for _, row in df.iterrows():
        user_id = row["user_id"]
        post_id = row["post_id"]
        liked = row["liked"]

        if user_id not in user_embeddings:
            continue

        # find post index
        try:
            post_idx = post_df[post_df["post_id"] == post_id].index[0]
        except:
            continue

        user_vec = user_embeddings[user_id]
        post_vec = post_embeddings[post_idx]

        # cosine similarity
        sim = cosine_similarity([user_vec], [post_vec])[0][0]

        features.append([sim, row["rating"]])
        labels.append(liked)

    X = np.array(features)
    y = np.array(labels)

    print("Training model...")
    model = LogisticRegression()
    model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print("✅ Ranker trained and saved")


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def rank_posts(user_id, candidate_indices):
    post_df = pd.read_csv(POST_MAP_PATH)

    post_embeddings = np.load(POST_EMB_PATH)
    user_embeddings = np.load(USER_EMB_PATH, allow_pickle=True).item()

    model = load_model()

    user_vec = user_embeddings[user_id]

    ranked = []

    for idx in candidate_indices:
        post_vec = post_embeddings[idx]

        sim = cosine_similarity([user_vec], [post_vec])[0][0]

        score = model.predict_proba([[sim, 4]])[0][1]

        ranked.append((idx, score))

    ranked = sorted(ranked, key=lambda x: x[1], reverse=True)

    return [i[0] for i in ranked]


if __name__ == "__main__":
    train_ranker()