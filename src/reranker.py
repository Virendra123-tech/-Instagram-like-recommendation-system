import pandas as pd
import numpy as np


def apply_reranking(df, top_k=10):
    """
    Input: DataFrame with columns [post_id, caption, score]
    Output: reranked DataFrame
    """

    if df.empty:
        return df

    df = df.copy()

    # ----------------------------
    # 1. Freshness (if available)
    # ----------------------------
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        max_time = df["timestamp"].max()

        df["freshness_score"] = (df["timestamp"] - max_time).dt.total_seconds()

        # normalize safely
        if df["freshness_score"].abs().max() != 0:
            df["freshness_score"] = df["freshness_score"] / df["freshness_score"].abs().max()
        else:
            df["freshness_score"] = 0

        df["final_score"] = df["score"] + 0.1 * df["freshness_score"]
    else:
        df["final_score"] = df["score"]

    # ----------------------------
    # 2. Diversity (simple)
    # ----------------------------
    selected = []
    seen_words = set()

    df = df.sort_values("final_score", ascending=False)

    for _, row in df.iterrows():
        words = set(str(row["caption"]).lower().split())

        if len(seen_words.intersection(words)) < 3:
            selected.append(row)
            seen_words.update(words)

        if len(selected) == top_k:
            break

    return pd.DataFrame(selected)


# ✅ TEST BLOCK (so you see output when running this file)
if __name__ == "__main__":
    sample = pd.DataFrame({
        "post_id": [1, 2, 3],
        "caption": ["gym workout tips", "fitness routine", "travel blog"],
        "score": [0.9, 0.85, 0.7]
    })

    result = apply_reranking(sample, top_k=2)

    print("\n✅ Reranker Test Output:")
    print(result)