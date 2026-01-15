from pydantic_settings import BaseSettings
from typing import Dict, Any
import logging

class Settings(BaseSettings):
    APP_NAME: str = "Recommendation System Microservice"
    ENVIRONMENT: str = "development"
    DOMAIN: str = "general"
    
    # Redis Configuration
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    # Domain Profiles configuration
    # This allows switching behavior without code changes
    DOMAIN_PROFILES: Dict[str, Dict[str, Any]] = {
        "ecommerce": {
            "interaction_weights": {"view": 1.0, "cart": 3.0, "purchase": 5.0},
            "hybrid_weights": {"collaborative": 0.7, "content": 0.3},
            "cold_start_strategy": "popular"
        },
        "lms": {
            "interaction_weights": {"view": 1.0, "enroll": 3.0, "complete": 5.0},
            "hybrid_weights": {"collaborative": 0.6, "content": 0.4},
            "cold_start_strategy": "popular"
        },
        "general": {
            "interaction_weights": {"view": 1.0, "click": 2.0, "like": 3.0},
            "hybrid_weights": {"collaborative": 0.5, "content": 0.5},
            "cold_start_strategy": "random"
        }
    }

    @property
    def CURRENT_PROFILE(self) -> Dict[str, Any]:
        return self.DOMAIN_PROFILES.get(self.DOMAIN, self.DOMAIN_PROFILES["general"])

    class Config:
        env_file = ".env"

settings = Settings()

# Validation logger
logger = logging.getLogger("config")

def get_interaction_weight(interaction_type: str) -> float:
    weights = settings.CURRENT_PROFILE.get("interaction_weights", {})
    return weights.get(interaction_type, 1.0)

def get_hybrid_weights() -> Dict[str, float]:
    return settings.CURRENT_PROFILE.get("hybrid_weights", {"collaborative": 0.5, "content": 0.5})

# Validate on import
if settings.DOMAIN not in settings.DOMAIN_PROFILES:
    logger.warning(f"Domain '{settings.DOMAIN}' not found in profiles. Using 'general' fallback.")
