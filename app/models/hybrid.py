from app.models.collaborative import CollaborativeFiltering
from app.models.content_based import ContentBasedFiltering
from app.services.cold_start import ColdStartService
from app.config import get_hybrid_weights

class HybridRecommender:
    def __init__(self):
        self.cf = CollaborativeFiltering()
        self.cb = ContentBasedFiltering()
        self.cold_start = ColdStartService()
        
        # Load weights from config
        weights = get_hybrid_weights()
        self.w_cf = weights.get("collaborative", 0.7)
        self.w_cb = weights.get("content", 0.3)

    def train(self):
        """Train all recommendation components"""
        print("Starting Hybrid Training...")
        
        # Train all components
        self.cf.train()
        self.cb.train()
        self.cold_start.compute_popular_items()
        
        print("Hybrid Training Complete.")

    def load_models(self):
        """Load all trained models"""
        cf_loaded = self.cf.load_model()
        cb_loaded = self.cb.load_model()
        cs_loaded = self.cold_start.load_popular_items()
        
        return cf_loaded or cb_loaded or cs_loaded

    def predict(self, user_id, n=10):
        """
        Hybrid Prediction using Weighted Reciprocal Rank Fusion (W-RRF)
        """
        # Ensure models are loaded
        self.load_models()
        
        # 1. Get Recommendations from each model
        candidates_n = n * 2
        
        cf_recs = self.cf.predict(user_id, n=candidates_n)
        cb_recs = self.cb.predict(user_id, n=candidates_n)
        
        # If both fail, fallback to Cold Start
        if not cf_recs and not cb_recs:
            return self.cold_start.get_new_user_recommendations(n)
            
        # 2. Rank Fusion using Weighted RRF
        item_scores = {}
        
        def add_scores(recs, weight):
            for rank, item in enumerate(recs):
                # Score = weight / (rank + 1)
                score = weight / (rank + 1)
                if item in item_scores:
                    item_scores[item] += score
                else:
                    item_scores[item] = score
        
        add_scores(cf_recs, self.w_cf)
        add_scores(cb_recs, self.w_cb)
        
        # 3. Sort and Return
        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        recommended_ids = [item for item, score in sorted_items]
        
        # 4. Fill with popular items if needed
        if len(recommended_ids) < n:
            popular = self.cold_start.get_popular_items(n * 2)
            for item in popular:
                if item not in recommended_ids:
                    recommended_ids.append(item)
                if len(recommended_ids) >= n:
                    break
        
        return recommended_ids[:n]
