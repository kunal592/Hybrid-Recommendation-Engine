import numpy as np

def precision_at_k(recommended, actual, k):
    if not actual:
        return 0.0
    recommended = recommended[:k]
    successful = len(set(recommended) & set(actual))
    return successful / k

def recall_at_k(recommended, actual, k):
    if not actual:
        return 0.0
    recommended = recommended[:k]
    successful = len(set(recommended) & set(actual))
    return successful / len(actual)

def average_precision_at_k(recommended, actual, k):
    if not actual:
        return 0.0
    
    score = 0.0
    num_hits = 0.0
    
    for i, item in enumerate(recommended[:k]):
        if item in actual:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
            
    return score / min(len(actual), k)

def map_at_k(predictions, actuals, k):
    # predictions: dict {user_id: [items]}
    # actuals: dict {user_id: [items]}
    
    scores = []
    for user_id in actuals:
        if user_id in predictions:
            scores.append(average_precision_at_k(predictions[user_id], actuals[user_id], k))
        else:
            scores.append(0.0)
            
    return np.mean(scores) if scores else 0.0
