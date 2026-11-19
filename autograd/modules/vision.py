from typing import Dict, Tuple
import numpy as np
from itertools import product
from autograd.modules.base import Module, Optional, KeyedVector

class Convolution(Module):
    def __init__(self, c_in: int, c_out: int, x : Optional[Module] = None, kernel_size: int = 3):
        self.c_in = c_in
        self.c_out = c_out
        self.check_size(kernel_size)
        self.kernel_size = kernel_size
        super().__init__(
            inputs={"x": x},
            parameters={"kernel": np.random.normal(0, np.sqrt(2 / (c_in * kernel_size ** 2)), (c_in, c_out, kernel_size, kernel_size))}
        )

    def check_size(self, size : int):
        if size < 0:
            raise ValueError("Kernel size cannot be negative!")
        if size % 2 == 0:
            raise ValueError("Kernel size must be odd!")

    def check_dim(self, tensor: np.ndarray):
        if tensor.ndim != 4:
            raise ValueError(f"Dimension must be 4, current shape: {tensor.shape}")

    def pad(self, tensor: np.ndarray) -> np.ndarray:
        k = (self.kernel_size-1)//2
        (b, c, w, h) = tensor.shape
        padded_tensor = np.zeros((b, c, w+2*k, h+2*k))
        padded_tensor[:, :, k:w+k, k:h+k] = tensor
        return padded_tensor

    def calculate_output_channel(self, x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        (b, _, w_adjusted, h_adjusted) = x.shape
        k = self.kernel_size
        w = w_adjusted - k + 1
        h = h_adjusted - k + 1
        new_image = np.zeros((b, w, h))
        for (i, j) in product(np.arange(w), np.arange(h)):
            submatrix = x[:, :, i:i+k, j:j+k]
            new_image[:, i, j] = np.sum(submatrix * kernel, axis=(1, 2, 3))
        return new_image

    def apply_convolutions(self, x : np.ndarray, kernel: Optional[np.ndarray] = None) -> np.ndarray:
        kernel_ = self.parameters["kernel"] if kernel is None else kernel
        return np.stack([
            self.calculate_output_channel(x, kernel_[:, idx, :, :])
            for idx in range(kernel_.shape[1])
        ], axis=1)

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        x = inputs["x"]
        self.check_dim(x)
        x_padded = self.pad(x)
        return self.apply_convolutions(x_padded)

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        x = inputs["x"]
        self.check_dim(x)
        grad_padded = self.pad(grad)
        kernel = self.parameters["kernel"]
        inv_kernel = kernel[:, :, ::-1, ::-1].transpose((1, 0, 2, 3))
        inv_conv = self.apply_convolutions(grad_padded, kernel=inv_kernel)
        return KeyedVector({"x": inv_conv})

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        x = inputs["x"]
        self.check_dim(x)
        (_, _, w, h) = x.shape
        x_padded = self.pad(x)
        param_grads = np.zeros((self.c_in, self.c_out, self.kernel_size, self.kernel_size))
        for (in_c, out_c, i, j) in product(np.arange(self.c_in), np.arange(self.c_out), np.arange(self.kernel_size), np.arange(self.kernel_size)):
            param_grad = np.sum(grad[:, out_c] * x_padded[:, in_c, i:i+w, j:j+h])
            param_grads[in_c][out_c][i][j] = param_grad
        return KeyedVector({
            "kernel": param_grads
        })

class MaxPool(Module):
    def __init__(self, x : Optional[Module] = None, block_size: int = 2):
        self.block_size = block_size
        super().__init__(
            inputs={"x": x}
        )

    def pool(self, image: np.ndarray) -> np.ndarray:
        (w, h) = image.shape
        k = self.block_size
        pooled_image = np.zeros((1+(w-1)//k, 1+(h-1)//k))
        for (i, j) in product(np.arange(0, w, k), np.arange(0, h, k)):
            pooled_image[i//k][j//k] = np.max(image[i:i+k, j:j+k])
        return pooled_image

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        x = inputs["x"]
        self.check_dim(x)
        return np.stack([
            np.stack([self.pool(channel) for channel in item])
            for item in x
        ])

    def check_dim(self, tensor: np.ndarray):
        if tensor.ndim != 4:
            raise ValueError(f"Dimension must be 4, current shape: {tensor.shape}")

    def index_map(self, x: np.ndarray) -> Dict[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
        n = self.block_size
        (b, c, w, h) = x.shape
        index_map = {}
        for (i, ch, j0, k0) in product(range(b), range(c), range(0, w, n), range(0, h, n)):
            elements = [
                (x[i, ch, j, k], (i, ch, j, k))
                for (j, k) in product(range(j0, min(j0+n, w)), range(k0, min(k0+n, h)))
            ]
            argmax = max(elements)[1]
            index_map[argmax] = (i, ch, j0//n, k0//n)
        return index_map

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        x = inputs["x"]
        self.check_dim(x)
        input_grad = np.zeros(x.shape)
        index_map = self.index_map(x)
        for in_idx, out_idx in index_map.items():
            input_grad[in_idx] = grad[out_idx]
        return KeyedVector({
            "x": input_grad
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        return KeyedVector()
