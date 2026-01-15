from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import pandas as pd
import os

router = APIRouter()

DATA_FILE = "data/interactions.csv"

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Initialize CSV if not exists
if not os.path.exists(DATA_FILE):
    df = pd.DataFrame(columns=["user_id", "item_id", "interaction_type", "timestamp", "value"])
    df.to_csv(DATA_FILE, index=False)

class Interaction(BaseModel):
    user_id: str = Field(..., description="Unique user identifier")
    item_id: str = Field(..., description="Unique item identifier")
    interaction_type: str = Field(..., description="Type of interaction (e.g., view, click, purchase)")
    timestamp: Optional[datetime] = Field(None, description="Timestamp of interaction (auto-generated if not provided)")
    value: Optional[float] = Field(1.0, description="Interaction value/weight", ge=0.0)

class InteractionResponse(BaseModel):
    status: str
    user_id: str
    item_id: str
    interaction_type: str

def log_interaction_to_csv(interaction: Interaction):
    """Background task to log interaction"""
    try:
        timestamp = interaction.timestamp or datetime.now()
        new_data = {
            "user_id": interaction.user_id,
            "item_id": interaction.item_id,
            "interaction_type": interaction.interaction_type,
            "timestamp": timestamp,
            "value": interaction.value
        }
        df = pd.DataFrame([new_data])
        df.to_csv(DATA_FILE, mode='a', header=False, index=False)
    except Exception as e:
        print(f"Error logging interaction: {e}")

@router.post("/", response_model=InteractionResponse)
async def log_interaction(interaction: Interaction, background_tasks: BackgroundTasks):
    """
    Log a user interaction with an item.
    
    This endpoint records user behavior (views, clicks, purchases, etc.)
    which is used for training the recommendation models.
    
    - **user_id**: User identifier
    - **item_id**: Item identifier
    - **interaction_type**: Type of interaction (must match configured weights)
    - **timestamp**: Optional timestamp (defaults to now)
    - **value**: Optional interaction value (defaults to 1.0)
    """
    background_tasks.add_task(log_interaction_to_csv, interaction)
    
    return InteractionResponse(
        status="recorded",
        user_id=interaction.user_id,
        item_id=interaction.item_id,
        interaction_type=interaction.interaction_type
    )
