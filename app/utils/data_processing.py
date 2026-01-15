import pandas as pd
import numpy as np
from datetime import datetime
from app.config import get_interaction_weight
import os

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"

class DataProcessor:
    def __init__(self, data_path="data/interactions.csv"):
        self.data_path = data_path

    def load_interactions(self) -> pd.DataFrame:
        if not os.path.exists(self.data_path):
            return pd.DataFrame(columns=["user_id", "item_id", "interaction_type", "timestamp", "value"])
        
        try:
            df = pd.read_csv(self.data_path)
            # Ensure timestamp is datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return pd.DataFrame(columns=["user_id", "item_id", "interaction_type", "timestamp", "value"])

    def process_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        # Apply weights based on interaction type
        df['weight'] = df['interaction_type'].apply(get_interaction_weight)
        
        # Apply Time Decay
        # Formula: value = weight * (1 / (1 + DecayRate * DaysOld))
        # Assuming explicit 'value' column is a modifier, else 1.0
        # If 'value' is present and meaningful (e.g. rating 1-5), multiply it? 
        # For implicit feedback (clicks), value might be 1.0. 
        # Let's assume 'value' is existing interaction value (e.g. video watch duration ratio or 1)
        
        now = datetime.now()
        df['days_diff'] = (now - df['timestamp']).dt.days
        # Cap negative days (future dates) to 0
        df['days_diff'] = df['days_diff'].apply(lambda x: max(0, x))
        
        # Decay factor: half-life logic or simple inverse
        # Using simple inverse decay: older events have less weight
        # decay_rate = 0.05
        df['time_decay'] = 1 / (1 + 0.05 * df['days_diff'])
        
        # Final Score
        # If original 'value' is NaN, treat as 1
        df['value'] = df['value'].fillna(1.0)
        df['score'] = df['weight'] * df['value'] * df['time_decay']
        
        return df[['user_id', 'item_id', 'score']]

    def get_user_item_matrix(self, df: pd.DataFrame):
        """
        Returns a sparse pivot table of user-item interactions
        """
        if df.empty:
            return None, [], []
            
        # Aggregate duplicates (sum scores)
        grouped = df.groupby(['user_id', 'item_id'])['score'].sum().reset_index()
        
        # Create matrix
        matrix = grouped.pivot(index='user_id', columns='item_id', values='score').fillna(0)
        
        return matrix, matrix.index.tolist(), matrix.columns.tolist()
