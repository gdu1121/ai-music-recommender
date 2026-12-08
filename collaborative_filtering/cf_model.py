from __future__ import annotations
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

def cf_fit(histories: list[list[int]], n_items: int, top_k: int = 30):
    """Collaborative Filtering (User-Based Cosine KNN) matching eval_lib interface.
    
    Args:
        histories: list of ordered item-id lists (0 .. n_items-1) per training user.
        n_items: total number of candidate songs.
        top_k: number of nearest neighbor users to aggregate.
    Returns:
        scorer(history: list[int]) -> np.ndarray of shape (n_items,)
    """
    n_users = len(histories)
    rows, cols, vals = [], [], []
    for u, seq in enumerate(histories):
        if not seq:
            continue
        # Slight recency weighting within the user's chronological history
        seq_len = len(seq)
        for pos, item in enumerate(seq):
            if 0 <= item < n_items:
                rows.append(u)
                cols.append(item)
                vals.append(1.0 + 0.25 * (pos / max(1, seq_len - 1)))

    # Sparse User-Item matrix: shape (n_users, n_items)
    user_item = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)

    def scorer(history: list[int]) -> np.ndarray:
        if not history:
            return np.zeros(n_items, dtype=np.float32)

        # Build query user vector of shape (1, n_items)
        q_cols = [i for i in history if 0 <= i < n_items]
        if not q_cols:
            return np.zeros(n_items, dtype=np.float32)
        q_vals = np.ones(len(q_cols), dtype=np.float32)
        query_vec = csr_matrix((q_vals, ([0] * len(q_cols), q_cols)), shape=(1, n_items), dtype=np.float32)

        # Cosine similarity between query user and all training users: shape (n_users,)
        sims = cosine_similarity(query_vec, user_item).ravel()

        # Keep top-K nearest neighbors
        if top_k < len(sims):
            top_idx = np.argpartition(sims, -top_k)[-top_k:]
            top_sims = sims[top_idx]
            scores = np.asarray(top_sims @ user_item[top_idx]).ravel()
        else:
            scores = np.asarray(sims @ user_item).ravel()

        return scores.astype(np.float32)

    return scorer
