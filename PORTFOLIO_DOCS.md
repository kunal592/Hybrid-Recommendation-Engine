# Domain-Agnostic Hybrid Recommendation Engine

> **Role**: Lead Backend Engineer & Architect
> **Status**: Production-Ready Microservice

---

## 🚀 Executive Summary

### What We Built
A **highly scalable, low-latency recommendation microservice** designed to be **domain-agnostic**. Unlike traditional engines tightly coupled to a specific vertical (e.g., only movies or only products), this system allows for "plug-and-play" deployment across various industries—**E-commerce, Learning Management Systems (LMS), or Social Media**—simply by adjusting configuration profiles.

### What We Solved
1.  **The "Cold Start" Problem**: Implemented a smart fallback strategy that utilizes Content-Based Filtering and Global Popularity metrics to provide relevant suggestions to new users with zero history.
2.  **Domain Rigidity**: Solved the engineering challenge of hardcoded logic by abstracting interaction weights (e.g., `View` vs. `Buy`) into a dynamic configuration layer, making the engine versatile.
3.  **Real-Time Latency**: Achieved sub-millisecond inference times by architecting a tiered caching strategy using **Redis** for hot paths and pre-computed similarity matrices.

---

## 🏗️ System Architecture

This system uses a **Hybrid Architecture** combining Collaborative Filtering (CF) and Content-Based Filtering (CB) via a **Weighted Reciprocal Rank Fusion (W-RRF)** algorithm.

```mermaid
graph TD
    subgraph "Client Layer"
        User(User / Client App)
        Admin(Dashboard / Admin)
    end

    subgraph "API Gateway (FastAPI)"
        EP_Rec[GET /recommend]
        EP_Int[POST /interactions]
        EP_Train[POST /train]
    end

    subgraph "Data & State"
        Redis[(Redis Hot Cache)]
        DB[(Interaction DB)]
        Artifacts[Model Artifacts]
    end

    subgraph "Intelligence Engine"
        Hybrid[Hybrid Orchestrator]
        CF_Eng[Collaborative Filtering<br/>(User-Item Matrix)]
        CB_Eng[Content-Based Engine<br/>(Item Metadata)]
        Cold_Eng[Cold Start Service<br/>(Popularity/Trend)]
    end

    User -->|Request| EP_Rec
    User -->|Log Event| EP_Int
    Admin -->|Trigger| EP_Train

    EP_Rec -->|1. Check Cache| Redis
    Redis -.->|Hit| EP_Rec
    Redis -->|Miss| Hybrid

    Hybrid -->|2. Parallel Query| CF_Eng
    Hybrid -->|2. Parallel Query| CB_Eng
    
    CF_Eng & CB_Eng -->|3. Fallback| Cold_Eng
    
    CF_Eng -->|Load| Artifacts
    CB_Eng -->|Load| Artifacts
    
    EP_Train -->|Async Process| DB
    DB -->|Train| CF_Eng & CB_Eng
    CF_Eng & CB_Eng -->|Save| Artifacts
```

---

## 🛠️ Technology Stack

| Category | Technologies | Purpose |
| :--- | :--- | :--- |
| **Core Framework** | **FastAPI (Python)** | High-performance async API gateway. |
| **ML & Data** | **Scikit-Learn, NumPy, Pandas** | Matrix factorization, cosine similarity, dataframes. |
| **Caching** | **Redis** | In-memory storage for sub-ms frequent interaction retrieval. |
| **Task Queue** | **Background Tasks** | Non-blocking training and model reloads. |
| **Containerization** | **Docker** | Consistent deployment across environments. |
| **Serialization** | **Joblib** | Efficient model artifact persistence. |
| **Validation** | **Pydantic** | Strict schema validation for data integrity. |

---

## 🔄 Data Flow & Logic

### 1. The Hybrid Inference Pipeline
When a request comes in for `GET /recommend?user_id=123`:
1.  **Cache Check**: The system first checks Redis for pre-computed recommendations for this user.
2.  **Candidate Generation**:
    *   **Model A (CF)**: Looks for "users who liked what you liked".
    *   **Model B (CB)**: Looks for "items similar to items you viewed".
3.  **Fusion (W-RRF)**: The core innovation. We don't just average scores; we use **Weighted Reciprocal Rank Fusion**.
    *   _Formula_: `Score = (Weight_CF / Rank_CF) + (Weight_CB / Rank_CB)`
    *   This ensures that an item recommended highly by *both* models bubbles to the top, while an item only seen by one model is ranked lower.
4.  **Cold Start Fallback**: If the user has insufficient history (Result Count < N), the **Cold Start Service** injects highly-rated trending items to fill the gap.

### 2. Domain Adaptability (Config-Driven Design)
The system's behavior changes based on deployment configs (`app/config.py`). This allows us to reuse the same code for different clients.

*   **E-Commerce Profile**:
    *   Logic: `Review` (1.0) < `Cart` (3.0) < `Purchase` (5.0)
    *   Bias: Stronger weight on Collaborative Filtering (User trends).
*   **LMS (course) Profile**:
    *   Logic: `Preview` (1.0) < `Enroll` (3.0) < `Complete` (5.0)
    *   Bias: Stronger weight on Content-Based (Subject matter similarity).

---

## 📉 Key Metrics & Evaluation
The system exposes a `/metrics` endpoint for real-time monitoring of model health.

*   **Precision@K**: How many of the top 10 recommended items were actually relevant?
*   **Recall@K**: How many of the relevant items did we manage to find?
*   **MAP (Mean Average Precision)**: The overall quality score of the ranking system.

---

## 🔮 Future Roadmap
*   **Vector Database Integration**: Migrating from in-memory cosine similarity to **Milvus** or **Qdrant** for handling millions of items.
*   **Real-time Online Learning**: Implementing incremental matrix factorization to update user vectors instantly after an interaction, rather than waiting for batch retraining.
*   **A/B Testing Framework**: Built-in support for serving different model versions to different user segments.
