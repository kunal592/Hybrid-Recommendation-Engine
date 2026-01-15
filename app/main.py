from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging
from app.api import recommend, train, feedback, metrics
from app.config import settings
from app.models.hybrid import HybridRecommender

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global recommender instance
recommender = HybridRecommender()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    # Startup
    logger.info("="*60)
    logger.info(f"Starting {settings.APP_NAME}")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"Domain: {settings.DOMAIN}")
    logger.info("="*60)
    
    # Try to load existing models
    logger.info("Loading trained models...")
    models_loaded = recommender.load_models()
    
    if models_loaded:
        logger.info("✓ Models loaded successfully from artifacts")
    else:
        logger.warning("⚠ No trained models found. Run POST /train to train models.")
    
    logger.info("="*60)
    logger.info("Service ready. API docs: /docs")
    logger.info("="*60)
    
    yield
    
    # Shutdown
    logger.info("Shutting down gracefully...")

app = FastAPI(
    title=settings.APP_NAME,
    description="Domain-Agnostic Recommendation Microservice",
    version="1.0.0",
    lifespan=lifespan
)

# Include routers
app.include_router(recommend.router, prefix="/recommend", tags=["Recommendations"])
app.include_router(train.router, prefix="/train", tags=["Training"])
app.include_router(feedback.router, prefix="/interactions", tags=["Feedback"])
app.include_router(metrics.router, prefix="/metrics", tags=["Evaluation"])

@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and configuration.
    """
    return {
        "status": "healthy", 
        "domain": settings.DOMAIN,
        "environment": settings.ENVIRONMENT,
        "models_loaded": recommender.cf.is_loaded or recommender.cb.is_loaded
    }

@app.get("/")
async def root():
    """
    Root endpoint with service information.
    """
    return {
        "service": settings.APP_NAME,
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }
