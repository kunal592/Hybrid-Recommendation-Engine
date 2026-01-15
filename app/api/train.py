from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel
from app.models.hybrid import HybridRecommender
from app.utils.cache import cache
from datetime import datetime
import json
import os

router = APIRouter()

# Singleton instance
recommender = HybridRecommender()

class TrainingResponse(BaseModel):
    status: str
    message: str
    timestamp: str

def run_training_pipeline():
    """Background training task"""
    start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"[{start_time.isoformat()}] Starting training pipeline...")
    print(f"{'='*60}\n")
    
    try:
        recommender.train()
        duration = datetime.now() - start_time
        
        # Clear recommendation cache after training
        cache.clear_pattern("rec:*")
        
        # Log metadata
        log_entry = {
            "timestamp": start_time.isoformat(),
            "duration_seconds": duration.total_seconds(),
            "status": "success"
        }
        
        os.makedirs("data", exist_ok=True)
        with open("data/training_log.json", "a") as f:
            f.write(json.dumps(log_entry) + "\n")
        
        print(f"\n{'='*60}")
        print(f"✓ Training completed in {duration.total_seconds():.2f}s")
        print(f"✓ Models updated and cache cleared")
        print(f"{'='*60}\n")
            
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"✗ Training failed: {e}")
        print(f"{'='*60}\n")
        
        log_entry = {
            "timestamp": start_time.isoformat(),
            "status": "failed",
            "error": str(e)
        }
        with open("data/training_log.json", "a") as f:
            f.write(json.dumps(log_entry) + "\n")

@router.post("/", response_model=TrainingResponse)
async def train_model(background_tasks: BackgroundTasks):
    """
    Trigger offline model training.
    
    This endpoint starts a background training job that:
    1. Trains Collaborative Filtering model
    2. Trains Content-Based Filtering model
    3. Computes popular items for cold-start
    4. Clears recommendation cache
    5. Saves all artifacts to disk
    
    The request returns immediately while training runs in the background.
    Training typically takes 1-30 seconds depending on data size.
    """
    background_tasks.add_task(run_training_pipeline)
    
    return TrainingResponse(
        status="training_started",
        message="Model training running in background. Check logs for progress.",
        timestamp=datetime.now().isoformat()
    )
