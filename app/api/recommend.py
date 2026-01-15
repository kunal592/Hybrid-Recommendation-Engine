from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel, Field
from typing import List
from app.models.hybrid import HybridRecommender
from app.utils.cache import cache, CACHE_TTL_RECOMMENDATIONS

router = APIRouter()
recommender = HybridRecommender()

class RecommendationResponse(BaseModel):
    user_id: str
    recommended_items: List[str]
    count: int
    source: str = Field(description="'cache' or 'model'")

@router.get("/", response_model=RecommendationResponse)
async def get_recommendations(
    user_id: str = Query(..., description="User ID to get recommendations for"), 
    n: int = Query(10, description="Number of items to recommend", ge=1, le=50)
):
    """
    Get personalized recommendations for a user.
    
    - **user_id**: Unique identifier for the user
    - **n**: Number of recommendations (1-50)
    
    Returns recommendations from cache if available, otherwise computes fresh.
    """
    cache_key = f"rec:{user_id}:{n}"
    
    # Check cache
    cached_recs = cache.get(cache_key)
    if cached_recs:
        return RecommendationResponse(
            user_id=user_id,
            recommended_items=cached_recs,
            count=len(cached_recs),
            source="cache"
        )
        
    # Predict
    try:
        recommended_items = recommender.predict(user_id, n=n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")
    
    # Store in cache
    cache.set(cache_key, recommended_items, ttl=CACHE_TTL_RECOMMENDATIONS)
    
    return RecommendationResponse(
        user_id=user_id,
        recommended_items=recommended_items,
        count=len(recommended_items),
        source="model"
    )
