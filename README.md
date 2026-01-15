# Domain-Agnostic Recommendation Microservice

A production-ready, highly scalable recommendation engine built with **FastAPI**, **Scikit-Learn**, and **Redis**. Designed to be plug-and-play for any domain (E-commerce, LMS, Social).

## 🚀 Key Features

*   **Hybrid Intelligence:** Combines **Collaborative Filtering** (User behavior) + **Content-Based Filtering** (Item metadata).
*   **Cold-Start Handling:** Smart fallbacks to popularity and content similarity for new users.
*   **Performance:**
    *   **Redis Caching:** Sub-millisecond inference for frequent requests.
    *   **Background Training:** Non-blocking `/train` endpoint.
    *   **Sparse Matrices:** Efficient memory usage for large datasets.
*   **Domain Agnostic:** Configurable interaction weights (e.g., View=1, Buy=5) via `config.py`.

## 🏗️ Architecture

```mermaid
graph TD
    Client -->|GET /recommend| API[FastAPI Gateway]
    Client -->|POST /interactions| API
    
    API -->|Read| Cache[(Redis Cache)]
    Cache -->|Miss| Engine[Hybrid Engine]
    
    Engine -->|Score| CF[Collaborative Filtering]
    Engine -->|Score| CB[Content-Based]
    Engine -->|Score| Cold[Cold Start Service]
    
    CF -->|Load| Model[(Model Artifacts)]
    CB -->|Load| Model
    
    API -->|Async| Train[Training Worker]
    Train -->|Read| DB[(Interactions CSV/DB)]
    Train -->|Save| Model
```

## 🔌 API Reference

### 1. Get Recommendations
**GET** `/recommend?user_id=123&n=10`

**Response:**
```json
{
  "user_id": "123",
  "recommended_items": ["item_45", "item_12", "item_88"],
  "source": "model" 
}
```
*(Source indicates if result came from 'model' or 'cache')*

### 2. Log Interaction
**POST** `/interactions`

**Body:**
```json
{
  "user_id": "123",
  "item_id": "item_45",
  "interaction_type": "purchase", 
  "value": 1.0
}
```

### 3. Training & Health
*   **POST** `/train`: Triggers background retraining. Returns `200 OK` immediately.
*   **GET** `/metrics`: Returns Precision@K, Recall@K, MAP (if calculated).
*   **GET** `/health`: Service status.

## 🛠️ Setup & Run

### Prerequisites
*   Docker OR Python 3.9+
*   Redis (Optional, but recommended for caching)

### Option 1: Docker (Production)
```bash
docker build -t recommend-sys .
docker run -p 8000:8000 --env-file .env recommend-sys
```

### Option 2: Local Dev
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Redis (optional)
# redis-server

# 3. Run App
uvicorn app.main:app --reload
```

## 🧠 Scaling & Logic

*   **Data Pipeline:** Interactions are heavily weighted (Purchase > Click) and time-decayed (Recent > Old).
*   **Algorithm:** 
    *   **Candidate Generation:** Item-Item Sim (CF) + Tag Sim (CB).
    *   **Fusion:** Weighted Reciprocal Rank Fusion (W-RRF).
*   **Scaling:** 
    *   **Inference:** Horizontally scalable (Stateless API + Shared Redis).
    *   **Training:** Currently single-node. For massive scale (>1M users), replace `collaborative.py` with Spark/ALS `train.py` logic.

## 📊 Evaluation
Check `/metrics` for the latest offline evaluation results.
*   **Precision@10**: Measures relevancy in top 10.
*   **Recall@10**: Measures coverage of user interests.
