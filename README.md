# toy-autograd

This project is a standard coding exercise to build a **smaller, toy version of autograd** to improve my understanding of the design of PyTorch's autograd. I approached this by taking my high-level understanding of autograd (i.e., we recursively use the chain rule to compute gradients throughout the network) and *figured out myself* the most efficient way to actually implement an algorithm.

The resulting design was fairly similar to PyTorch, with a few key differences: the graph is built once with named `Variable` placeholders and then re-run on new inputs (rather than rebuilt on every forward pass), values and gradients are stored on the graph's nodes rather than on tensors, and each module owns its own parameters. Gradients are also recomputed from scratch on every `backward()` call rather than accumulated, so there's no need to zero them between steps.

I create modules for building MLPs and CNNs, and use these to train a CNN to do MNIST classification. Notably the field of inputs and outputs are *full tensors* rather than scalars, as some toy versions focus on.

We build graphs out of `Module` objects, call `forward()` to evaluate it, and call `backward()` to get the gradients for every parameter.

I primarily coded everything by hand but used AI for some debugging and simple design tweaks.

## What's in here

- Arithmetic: `+ - * /`, `**`, unary `-`, `exp` and `log`, all with NumPy broadcasting. If you mix in plain numbers or arrays they get wrapped as `Constant`s automatically.
- Activations: `ReLU`, `Tanh`, `Sigmoid`, `GELU`.
- Layers: `Linear`, `Convolution` (odd kernel sizes, same padding), `MaxPool`, `Softmax`.
- Shape ops: `Index`, `Stack`, `Concat`, `Reshape`, `Flatten`.
- Losses: `MSELoss` and `CrossEntropyLoss`.
- Composition: `Sequential`, `ResidualBlock`, and `Module.fold()`, which wraps any subgraph up as a single module.
- If you want a new elementwise op, you can subclass `ScalarFunctionModule` and just write the scalar version. Broadcasting (and summing the gradients back down afterwards) is handled for you.
- Training: there's only plain gradient descent for now (`GradientDescentOptimizer`). `Trainer` runs minibatch epochs and can plot the loss curve.
- You can save and load parameters as `.npz` files.

## Results

The MNIST notebook is in `training/mnist.ipynb`. The model is:

```
Conv(1->8, 3x3) -> ReLU -> MaxPool(2) -> Conv(8->16, 3x3) -> ReLU -> MaxPool(2)
  -> Flatten -> Linear(784->10) -> Softmax, cross-entropy loss
```

I trained it with SGD (lr 0.1, batch size 25) for 3 epochs over the 60k training images, and it gets 98.28% on the full 10k test set.

## Running it

To train:

```
pip install -r requirements.txt jupyter
PYTHONPATH=$PWD jupyter execute --inplace training/mnist.ipynb
```

MNIST gets downloaded through `kagglehub`. The trained weights are cached in `training/models/mnist_cnn.npz`, so if you want to train from scratch, either delete that file or set `retrain = True` in the notebook.
