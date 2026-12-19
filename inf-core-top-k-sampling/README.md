# Top-k Logit Filtering

Beginner | inference | decoding | sampling | top-k

### The problem, from first principles

Even with temperature scaling, a large vocabulary leaves tens of thousands of unlikely tokens with tiny positive probability; over hundreds of steps, sampling from that long tail produces gibberish. **Top-k filtering** keeps only the `k` highest-scoring tokens, sets every other logit to $-\infty$, and normalizes via softmax. Implement `top_k_filter(logits, k)`.

### From theory to code

```python
def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray: ...
```

### Constraints

- `logits` is a 1-D NumPy array; `k >= 1`. Raise `ValueError` if `k < 1` or `logits` is empty.
- If `k >= len(logits)`, keep all tokens and normalize via numerically stable softmax.
- Otherwise, keep the `k` largest logits (breaking ties deterministically by lower index first), mask all other entries to `-inf`, and return the normalized probability vector summing to `1.0`.
- Do not mutate `logits`.

### Hints

<details>
<summary>Hint: Stable sorting for ties</summary>

`np.argsort(-arr, kind='stable')[:k]` selects the top `k` indices deterministically with lower index winning ties. Set a boolean mask or `-np.inf` vector, then call softmax (`inf-core-temperature-softmax`).

</details>
