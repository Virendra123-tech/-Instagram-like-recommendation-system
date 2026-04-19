# System Architecture
User
 ↓
User Embedding
 ↓
FAISS (Candidate Generation)
 ↓
ML Ranker (Logistic Regression)
 ↓
Re-Ranker (Diversity + Freshness)
 ↓
Final Recommendations
# Tech Stack
Python
Pandas, NumPy
Scikit-learn
Sentence Transformers
FAISS
FastAPI
Uvicorn
# Dataset
MovieLens Dataset
Used to simulate user–post interactions
Ratings converted into likes
# Pipeline Steps
1️⃣ Data Preprocessing
Load ratings.csv and movies.csv
Merge datasets
Convert ratings → liked (binary)
Clean text
Save processed dataset
python src/preprocess.py
2️⃣ Generate Embeddings
Convert post captions into vector embeddings
Store embeddings and mapping
python src/embedder.py
3️⃣ Create User Profiles
Aggregate embeddings of liked posts
Generate user preference vectors
python src/user_profile.py
4️⃣ Build FAISS Index
Store post embeddings for fast similarity search
python src/faiss_index.py
5️⃣ Train Ranking Model
Train Logistic Regression model
Predict user engagement probability
python src/ranker.py
6️⃣ Generate Recommendations
Candidate generation (FAISS)
Ranking (ML model)
Re-ranking (diversity + freshness)
python src/recommender.py
7️⃣ Run API
Start the server
uvicorn api.main:app --reload
