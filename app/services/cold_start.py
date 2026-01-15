from typing import List
import pandas as pd
import joblib
import os
from app.utils.data_processing import DataProcessor

class ColdStartService:
    def __init__(self, artifacts_dir="data/artifacts"):
        self.processor = DataProcessor()
        self.artifacts_dir = artifacts_dir
        self.cache_path = os.path.join(artifacts_dir, "popular_items.joblib")
        self.popular_items = []
        self.is_loaded = False

    def compute_popular_items(self):
        """Calculate popularity based on interaction frequency/scores"""
        df = self.processor.load_interactions()
        processed = self.processor.process_interactions(df)
        
        if processed.empty:
            # Fallback if no data
            return ["1", "2", "3"]
            
        # Group by item_id and sum scores
        popular = processed.groupby('item_id')['score'].sum().sort_values(ascending=False)
        self.popular_items = popular.index.tolist()
        
        # Save to artifacts
        os.makedirs(self.artifacts_dir, exist_ok=True)
        joblib.dump(self.popular_items, self.cache_path)
        print(f"Popular items cached: {len(self.popular_items)} items")
        
        return self.popular_items

    def load_popular_items(self):
        """Load popular items from cache"""
        if self.is_loaded and self.popular_items:
            return True
            
        if os.path.exists(self.cache_path):
            try:
                self.popular_items = joblib.load(self.cache_path)
                self.is_loaded = True
                return True
            except Exception as e:
                print(f"Error loading popular items: {e}")
                
        return False

    def get_popular_items(self, n: int = 10) -> List[str]:
        """Get top N popular items"""
        if not self.load_popular_items():
            # Compute on-the-fly if not cached
            self.compute_popular_items()
            
        return self.popular_items[:n] if self.popular_items else []

    def get_new_user_recommendations(self, n: int = 10) -> List[str]:
        """Recommendations for new users (cold start)"""
        return self.get_popular_items(n)
