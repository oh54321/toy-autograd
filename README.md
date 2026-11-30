# toy-autograd

This is one of many examples of a small autograd library written from scratch in NumPy. I built this primarily to understand how PyTorch's autograd works, and used the library to train a CNN to 98% on MNIST.

I wrote most of the library by hand and used agents for debugging, smaller design tweaks, and some cleanup.

## Why

I knew at a high level how autograd / backprop works  -- use the chain rule recursively to get gradients through a network -- but did not understand different ways to implement it optimally. Instead of just reading PyTorch's implementation, I tried working out an algorithm myself before looking at how PyTorch / TensorFlow do it.

My library ended up pretty close to PyTorch, with a few differences:
- You build the graph once with named `Variable`s and then re-run it on new inputs, instead of rebuilding it every forward pass.
- Values and gradients live on the graph nodes, not on tensors.
- Each module owns its own parameters.
- `backward()` recomputes gradients from scratch, so you don't have to zero them between steps.

Everything works on full tensors, not just scalars like a lot of toy versions.

## Quick example

```python
import numpy as np
from autograd.modules.scalars import Variable

x = Variable("x")
y = Variable("y")
f = (x * y + x.exp()).log()

f.forward({"x": np.array(1.0), "y": np.array(3.0)})
f.backward()
print(x.grad, y.grad)  # 1.0 0.1749
```

You can call `forward()` again with new values and reuse the same graph. `backward()` also returns the gradients for every parameter in the graph, which is what the optimizer uses.

## Overview of Implemented Modules

- **Arithmetic:** `+ - * /`, `**`, negation, `exp`, `log`, all with NumPy broadcasting. Plain numbers and arrays get wrapped as `Constant`s automatically.
- **Activations:** `ReLU`, `Tanh`, `Sigmoid`, `GELU`
- **Layers:** `Linear`, `Convolution` (odd kernel sizes, same padding), `MaxPool`, `Softmax`
- **Shape ops:** `Index`, `Stack`, `Concat`, `Reshape`, `Flatten`
- **Losses:** `MSELoss`, `CrossEntropyLoss`
- **Composition:** `Sequential`, `ResidualBlock`, and `Module.fold()`, which wraps any subgraph into a single module
- **Training:** plain gradient descent (`GradientDescentOptimizer`) and a `Trainer` that runs minibatch epochs and plots the loss
- Saving and loading parameters as `.npz` files

To add a new elementwise op, subclass `ScalarFunctionModule` and write the scalar version. The class handeles broadcasting and summing gradients.

## MNIST

The notebook is at `training/mnist.ipynb`. The model is:

```
Conv(1->8, 3x3) -> ReLU -> MaxPool(2) -> Conv(8->16, 3x3) -> ReLU -> MaxPool(2)
  -> Flatten -> Linear(784->10) -> Softmax, cross-entropy loss
```

Trained with SGD (lr 0.1, batch size 25) for 3 epochs on the 60k training images, it gets 98.28% on the 10k test set.

To run it:

```bash
pip install -r requirements.txt jupyter
PYTHONPATH=$PWD jupyter execute --inplace training/mnist.ipynb
```

MNIST downloads through `kagglehub`. Trained weights are saved to `training/models/mnist_cnn.npz`, so delete that file or set `retrain = True` in the notebook if you want to train from scratch.

## Tests

```bash
pip install pytest
PYTHONPATH=$PWD pytest test
```

Most modules are checked against numerical gradients (`test/gradcheck.py`).
