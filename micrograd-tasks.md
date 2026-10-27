# Build micrograd: task list

Each task builds on the ones before it. Every task says what your code must be able to do, not how to do it.
Ground truth for every gradient task: PyTorch on the same computation.

---

## Phase 1 — Numbers and expressions (forward only)

1. Wrap a number in your own type and print it.
2. Add two wrapped numbers and multiply two wrapped numbers, getting a wrapped result with the correct value.
3. Mix wrapped numbers with plain Python ints/floats on either side: `a + 1`, `2 * a`, `1 - a`, `a / 3`.
4. Support negation, subtraction, division, and raising to a constant power.
5. Support `exp`, `log`, `tanh`, and `relu` on a wrapped number.
6. Given the final result of an expression, list every intermediate and input value that produced it, along with the operation that produced each one.

## Phase 2 — Gradients

7. For `c = a * b`, call one method on `c` and afterwards read off `dc/da` and `dc/db`.
8. Make Task 7 work for every operation from Tasks 2–5, each on its own.
9. For a chained expression such as `e = (a * b + c).tanh()`, a single call on `e` gives correct gradients for `a`, `b`, and `c`.
10. Get correct gradients when one value is used more than once: `a * a`, `a + a`, and `b = 2 * a; c = a + b`.
11. Get correct gradients for a deep expression with branches and merges (at least 20 operations), no matter what order you built it in.
12. Reset all gradients in an expression to zero, then backprop again and get the same answer as the first time.
13. Write a test that builds random expressions from your operations and checks every gradient against PyTorch to within 1e-6.
14. Write a second check that compares gradients against finite differences, without using PyTorch.

## Phase 3 — Neural network on top

15. Build a neuron: random weights and a bias, takes a list of inputs, returns one activated output.
16. Build a layer of neurons, then an MLP made of layers with configurable sizes, e.g. `MLP(3, [4, 4, 1])`.
17. Get a flat list of all trainable parameters of an MLP, and count them.
18. Run the MLP on 4 hand-written 3-dimensional inputs and compute the mean squared error against 4 targets.
19. Do one gradient-descent step on all parameters and confirm the loss went down.
20. Write a training loop that fits those 4 examples to a loss below 1e-3.

## Phase 4 — A real (toy) task

21. Generate a 2D two-class dataset (e.g. two interleaving moons, about 100 points).
22. Train a binary classifier on it using a margin or logistic loss plus L2 regularization, with minibatches and a decaying learning rate.
23. Reach at least 95% training accuracy.
24. Add a numerically stable softmax + cross-entropy, and train a 3-class classifier on a 2D dataset with 3 clusters.

---

**Done when:** Task 13's random test passes and Task 24 trains to high accuracy.
