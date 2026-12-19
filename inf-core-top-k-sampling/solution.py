import numpy as np


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """Keep the top-k logits, mask the rest to -inf, and return softmax probabilities."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0 or k < 1:
        raise ValueError("logits must be non-empty and k >= 1")
    k_eff = min(k, arr.size)
    top_idx = np.argsort(-arr, kind="stable")[:k_eff]
    kept = arr[top_idx]
    shifted = kept - np.max(kept)
    exps = np.exp(shifted)
    probs = np.zeros_like(arr, dtype=np.float64)
    probs[top_idx] = exps / np.sum(exps)
    return probs
