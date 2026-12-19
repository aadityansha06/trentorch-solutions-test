# Temperature Scaling & Greedy Decoding

Beginner | inference | softmax | temperature | decoding

### The problem, from first principles

At the end of a transformer forward pass, the unembedding head outputs raw **logits** $z \in \mathbb{R}^{|V|}$. Before selecting the next token, inference scales the logits by temperature $T$ and applies a numerically stable softmax to turn them into probabilities (or collapses to greedy `argmax` when $T = 0$). Implement `logits_to_probs` and `greedy_decode`.

### From theory to code

```python
def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray: ...
def greedy_decode(logits: np.ndarray) -> int: ...
```

### Constraints

- `logits` is a 1-D NumPy array of floats. Do not mutate `logits`.
- If `temperature < 0`, raise `ValueError`.
- If `temperature == 0`, `logits_to_probs` returns a float64 vector of the same shape with `1.0` at `int(np.argmax(logits))` and `0.0` elsewhere.
- For `temperature > 0`, scale by `1 / temperature` and subtract the maximum before exponentiating so large logits never overflow to `NaN`.
- `greedy_decode(logits)` returns the Python `int` index of the largest logit (lowest index on ties, matching `np.argmax`).

### Hints

<details>
<summary>Hint: Subtract max before exp</summary>

Compute `scaled = logits.astype(np.float64) / temperature`, then `shifted = scaled - np.max(scaled)`, then normalize `np.exp(shifted)`.

</details>
