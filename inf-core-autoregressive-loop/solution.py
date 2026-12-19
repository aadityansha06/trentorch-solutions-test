from collections.abc import Callable
import numpy as np


def generate_tokens(
    prompt_ids: list[int],
    step_fn: Callable[[list[int]], np.ndarray],
    eos_id: int,
    max_new_tokens: int,
) -> list[int]:
    """Run greedy autoregressive generation until eos_id or max_new_tokens."""
    if max_new_tokens <= 0:
        return []
    context = list(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        logits = np.asarray(step_fn(list(context)))
        next_id = int(np.argmax(logits))
        context.append(next_id)
        generated.append(next_id)
        if next_id == eos_id:
            break
    return generated
