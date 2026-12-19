import numpy as np


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert raw 1-D logits to probabilities using temperature-scaled softmax."""
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    arr = np.asarray(logits, dtype=np.float64)
    if temperature == 0:
        probs = np.zeros_like(arr, dtype=np.float64)
        probs[int(np.argmax(arr))] = 1.0
        return probs
    scaled = arr / temperature
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def greedy_decode(logits: np.ndarray) -> int:
    """Return the token index with the highest logit."""
    return int(np.argmax(logits))
