import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
from app.utils.data_processing import DataProcessor

class CollaborativeFiltering:
    def __init__(self, artifacts_dir="data/artifacts"):
        self.artifacts_dir = artifacts_dir
        self.model_path = os.path.join(artifacts_dir, "cf_model.joblib")
        self.processor = DataProcessor()
        
        self.user_ids = []
        self.item_ids = []
        self.matrix = None # User-Item Matrix
        self.item_similarity = None
        self.is_loaded = False
        
    def train(self):
        print("Training Collaborative Filtering...")
        raw_data = self.processor.load_interactions()
        processed_data = self.processor.process_interactions(raw_data)
        
        if processed_data.empty:
            print("No data for CF training.")
            return

        self.matrix, self.user_ids, self.item_ids = self.processor.get_user_item_matrix(processed_data)
        
        # Convert to sparse matrix
        sparse_matrix = sparse.csr_matrix(self.matrix.values)
        
        # Calculate Item-Item Similarity
        # (Transpose to get Item vectors as rows)
        item_matrix = sparse_matrix.T
        self.item_similarity = cosine_similarity(item_matrix, dense_output=False)
        
        # Save artifacts
        os.makedirs(self.artifacts_dir, exist_ok=True)
        joblib.dump({
            'user_ids': self.user_ids,
            'item_ids': self.item_ids,
            'matrix': self.matrix, # Storing dense for now, optimize to sparse for defaults if needed
            'item_similarity': self.item_similarity
        }, self.model_path)
        
        print(f"CF Training Complete. Model saved to {self.model_path}")
        self.is_loaded = True

    def load_model(self):
        if self.is_loaded:
            return True
        
        if not os.path.exists(self.model_path):
            return False
            
        try:
            print(f"Loading CF model from {self.model_path}...")
            data = joblib.load(self.model_path)
            self.user_ids = data['user_ids']
            self.item_ids = data['item_ids']
            self.matrix = data['matrix']
            self.item_similarity = data['item_similarity']
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Error loading CF model: {e}")
            return False

    def predict(self, user_id, n=10):
        if not self.load_model():
            return []
            
        if user_id not in self.user_ids:
            return [] # New user
            
        user_idx = self.user_ids.index(user_id)
        
        # User's interactions (vector)
        user_vector = self.matrix.iloc[user_idx].values
        
        # Item-Based CF Prediction: Score = UserVector DOT ItemSimilarityMatrix
        if sparse.issparse(self.item_similarity):
            scores = self.item_similarity.dot(user_vector)
        else:
            scores = self.item_similarity.dot(user_vector)
            
        # Create (item, score) list
        item_scores = list(zip(self.item_ids, scores))
        
        # Sort by score
        item_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Filter seen items (Logic: Recommend items with high score, filtering out what user definitely interacted with?)
        # For simplicity, filtering out items user has already provided implicit feedback for (score > 0)
        seen_indices = np.where(user_vector > 0)[0]
        seen_items = set([self.item_ids[i] for i in seen_indices])
        
        recommendations = [item for item, score in item_scores if item not in seen_items]
        
        return recommendations[:n]
