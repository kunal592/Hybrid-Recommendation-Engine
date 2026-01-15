import redis
import json
import logging
from typing import Optional, Any
from app.config import settings

logger = logging.getLogger(__name__)

# Cache TTL constants (in seconds)
CACHE_TTL_RECOMMENDATIONS = 1800  # 30 minutes
CACHE_TTL_POPULAR = 3600  # 1 hour
CACHE_TTL_METRICS = 600  # 10 minutes

class RedisCache:
    def __init__(self):
        self.enabled = False
        self.client = None
        self._initialize()

    def _initialize(self):
        """Initialize Redis connection with graceful fallback"""
        try:
            self.client = redis.Redis(
                host=settings.REDIS_HOST, 
                port=settings.REDIS_PORT, 
                db=settings.REDIS_DB, 
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2
            )
            self.client.ping()
            self.enabled = True
            logger.info(f"✓ Redis connected: {settings.REDIS_HOST}:{settings.REDIS_PORT}")
        except redis.ConnectionError:
            logger.warning("⚠ Redis unavailable. Caching disabled. Service will continue without cache.")
            self.enabled = False
        except Exception as e:
            logger.error(f"⚠ Redis initialization error: {e}. Caching disabled.")
            self.enabled = False

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        if not self.enabled:
            return None
        
        try:
            val = self.client.get(key)
            if val:
                logger.debug(f"Cache HIT: {key}")
                return json.loads(val)
            logger.debug(f"Cache MISS: {key}")
        except Exception as e:
            logger.error(f"Redis get error for key '{key}': {e}")
        
        return None

    def set(self, key: str, value: Any, ttl: int = CACHE_TTL_RECOMMENDATIONS):
        """Set value in cache with TTL"""
        if not self.enabled:
            return
        
        try:
            self.client.setex(key, ttl, json.dumps(value))
            logger.debug(f"Cache SET: {key} (TTL: {ttl}s)")
        except Exception as e:
            logger.error(f"Redis set error for key '{key}': {e}")

    def delete(self, key: str):
        """Delete key from cache"""
        if not self.enabled:
            return
        
        try:
            self.client.delete(key)
            logger.debug(f"Cache DELETE: {key}")
        except Exception as e:
            logger.error(f"Redis delete error for key '{key}': {e}")

    def clear_pattern(self, pattern: str):
        """Clear all keys matching pattern (e.g., 'rec:*')"""
        if not self.enabled:
            return
        
        try:
            keys = self.client.keys(pattern)
            if keys:
                self.client.delete(*keys)
                logger.info(f"Cleared {len(keys)} cache keys matching '{pattern}'")
        except Exception as e:
            logger.error(f"Redis clear pattern error: {e}")

# Global singleton instance
cache = RedisCache()
