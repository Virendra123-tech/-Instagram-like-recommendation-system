import pandas as pd
import os

def load_data():
    ratings = pd.read_csv("C:\\Users\\user\\Downloads\\ratings.csv")
    movies = pd.read_csv("C:\\Users\\user\\Downloads\\movies.csv")
    return ratings, movies

def preprocess():
    ratings, movies = load_data()

    df = pd.merge(ratings, movies, on="movieId")

    df.rename(columns={
        "userId": "user_id",
        "movieId": "post_id",
        "title": "caption"
    }, inplace=True)

    df["liked"] = df["rating"].apply(lambda x: 1 if x >= 4 else 0)

    df["caption"] = df["caption"].str.lower()

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")

    df = df[["user_id", "post_id", "caption", "rating", "liked", "timestamp"]]

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv("data/processed/clean_data.csv", index=False)

    print("Done preprocessing")

if __name__ == "__main__":
    preprocess()