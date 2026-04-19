from fastapi import FastAPI
import sys
import os

# Fix import path (important)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.recommender import recommend

app = FastAPI(title="Instagram Recommendation API")


@app.get("/")
def home():
    return {"message": "Recommendation API is running 🚀"}


@app.get("/recommend")
def get_recommendations(user_id: int, top_k: int = 5):
    try:
        recs = recommend(user_id=user_id, top_k=top_k)

        return {
            "user_id": user_id,
            "recommendations": recs.to_dict(orient="records")
        }

    except Exception as e:
        return {"error": str(e)}