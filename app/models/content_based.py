import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from app.utils.data_processing import DataProcessor

class ContentBasedFiltering:
    def __init__(self, item_path="data/items.csv", artifacts_dir="data/artifacts"):
        self.item_path = item_path
        self.artifacts_dir = artifacts_dir
        self.model_path = os.path.join(artifacts_dir, "cb_model.joblib")
        self.processor = DataProcessor()
        self.tfidf = TfidfVectorizer(stop_words='english')
        
        self.cosine_sim = None
        self.item_ids = []
        self.indices = None 
        self.is_loaded = False

    def load_items(self):
        if not os.path.exists(self.item_path):
            return pd.DataFrame()
        return pd.read_csv(self.item_path)

    def train(self, items_data=None):
        print("Training Content-Based Filtering...")
        df_items = self.load_items()
        if df_items.empty:
            print("No item data for Content-Based training.")
            return

        # Combine text features
        df_items['content'] = df_items['tags'].fillna('') + ' ' + \
                              df_items['description'].fillna('') + ' ' + \
                              df_items['category'].fillna('')
        
        self.item_ids = df_items['item_id'].tolist()
        
        # TF-IDF Matrix
        tfidf_matrix = self.tfidf.fit_transform(df_items['content'])
        
        # Compute Cosine Similarity
        self.cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
        
        # Mapping
        self.indices = pd.Series(df_items.index, index=df_items['item_id'])
        
        # Save model
        os.makedirs(self.artifacts_dir, exist_ok=True)
        joblib.dump({
            'cosine_sim': self.cosine_sim,
            'indices': self.indices,
            'item_ids': self.item_ids,
            'tfidf': self.tfidf # Optional: save if we want to transform valid query vectors later
        }, self.model_path)
            
        print(f"Content-Based Training Complete. Saved to {self.model_path}")
        self.is_loaded = True

    def load_model(self):
        if self.is_loaded:
            return True
        
        if not os.path.exists(self.model_path):
            return False
            
        try:
            print(f"Loading CB model from {self.model_path}...")
            data = joblib.load(self.model_path)
            self.cosine_sim = data['cosine_sim']
            self.indices = data['indices']
            self.item_ids = data['item_ids']
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Error loading CB model: {e}")
            return False

    def predict(self, user_id, n=10):
        if not self.load_model():
            return []
            
        # Get user history
        interactions = self.processor.load_interactions()
        processed = self.processor.process_interactions(interactions)
        
        if processed.empty:
            return []
            
        user_items = processed[processed['user_id'] == str(user_id)]
        if user_items.empty:
            return []
            
        # Get user's top liked items
        top_user_items = user_items.sort_values(by='score', ascending=False).head(5)['item_id'].tolist()
        
        item_scores = {}
        
        for item_id in top_user_items:
            # Handle str vs int mismatch in indices
            lookup_id = item_id
            if lookup_id not in self.indices:
                # Type coercion try
                if str(lookup_id) in self.indices:
                     lookup_id = str(lookup_id)
                elif isinstance(lookup_id, str) and lookup_id.isdigit() and int(lookup_id) in self.indices:
                     lookup_id = int(lookup_id)
                else:
                    continue
            
            idx = self.indices[lookup_id]
            
            # Get similarity scores for this item
            sim_scores = list(enumerate(self.cosine_sim[idx]))
            
            for i, score in sim_scores:
                rec_item_id = self.item_ids[i]
                if rec_item_id in item_scores:
                    item_scores[rec_item_id] += score
                else:
                    item_scores[rec_item_id] = score
                    
        # Sort
        sorted_scores = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Filter seen items
        seen_items = set(user_items['item_id'].tolist())
        recs = [item for item, score in sorted_scores if item not in seen_items]
        
        return recs[:n]
