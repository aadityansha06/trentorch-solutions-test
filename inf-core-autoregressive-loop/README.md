# Autoregressive Token Generation Loop

Beginner | inference | autoregressive | decoding | generation

### The problem, from first principles

An autoregressive decoder generates one token at a time: given the current sequence of token IDs, the model returns next-token logits, the decoder picks the next token ID, appends it to the running context, and repeats until either the end-of-sequence token (`eos_id`) is generated or `max_new_tokens` have been produced. Implement `generate_tokens(prompt_ids, step_fn, eos_id, max_new_tokens)`.

### From theory to code

```python
def generate_tokens(
    prompt_ids: list[int],
    step_fn,
    eos_id: int,
    max_new_tokens: int,
) -> list[int]: ...
```

### Constraints

- `step_fn(context_ids)` accepts a `list[int]` (the full prompt plus any tokens generated so far) and returns a 1-D NumPy array (or sequence) of logits over the vocabulary.
- At each step, pick `next_id = int(np.argmax(logits))` (greedy decoding).
- Append `next_id` to the generated output; if `next_id == eos_id`, stop immediately after appending `eos_id` (do not call `step_fn` again).
- If `max_new_tokens <= 0`, return `[]` without calling `step_fn`.
- Do not mutate `prompt_ids`. Return **only** the newly generated token IDs (not the prompt).

### Hints

<details>
<summary>Hint: Copy the prompt list</summary>

Start with `context = list(prompt_ids)` and `generated = []`. On each iteration (up to `max_new_tokens`), pass `list(context)` to `step_fn`, take `int(np.argmax(logits))`, append to both `context` and `generated`, and `break` if `next_id == eos_id`.

</details>
