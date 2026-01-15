from fastapi import APIRouter
import json
import os

router = APIRouter()

METRICS_FILE = "data/metrics.json"

@router.get("/")
async def get_metrics():
    """
    Get the latest model evaluation metrics (Precision@K, Recall@K, MAP@K).
    """
    if not os.path.exists(METRICS_FILE):
        return {
            "status": "in_progress",
            "message": "Metrics not yet calculated. Run /train or /evaluate."
        }
    
    try:
        with open(METRICS_FILE, "r") as f:
            metrics = json.load(f)
        return metrics
    except Exception as e:
        return {"error": str(e)}
