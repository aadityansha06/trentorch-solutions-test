# Gradient Accumulation

Intermediate | dist

### The problem

You want to train with a batch of 256 examples, but your GPU only holds 32 at a time. **Gradient accumulation** gives the same update: run 8 micro-batches of 32, add up their gradients without updating the weights, and take one optimizer step after the 8th.

Implement the class `GradAccumulator`. The class and signatures are already in the editor.

- `GradAccumulator(accum_steps)`: collects the gradients of `accum_steps` micro-batches. `accum_steps >= 1`.
- `backward(grad)`: adds one micro-batch gradient (a float or a NumPy array). It returns `None` for the first `accum_steps - 1` calls. On the `accum_steps`-th call it returns the **average** of the collected gradients (the sum divided by `accum_steps`) and starts over with an empty buffer.
- `pending` (a property): how many micro-batch gradients are in the buffer now.

And the function `effective_batch(micro_batch, accum_steps, workers=1)`, which returns the batch size one optimizer step really sees: `micro_batch * accum_steps * workers`.

### Example

```python
acc = GradAccumulator(3)
acc.backward(1.0)     # None
acc.backward(2.0)     # None
acc.backward(6.0)     # 3.0, the average of 1, 2 and 6
acc.pending           # 0: ready for the next step
effective_batch(32, 8, workers=4)   # 1024
```

### Constraints

- A returned gradient is a new object. Later calls must not change it, and the caller's own arrays must not be changed.
- Gradients added to one accumulator all have the same shape.

### Hints

<details>
<summary>Hint 1</summary>

Do not write `self.total += grad` on an array: that changes the **first** array the caller passed in, because NumPy adds in place. Write `self.total = self.total + grad` (or copy) instead.

</details>

<details>
<summary>Hint 2</summary>

Dividing by `accum_steps` at the end gives the same result as the full-batch mean only when every micro-batch has the same size.

</details>
