from typing import Dict, Optional
import numpy as np
from autograd.modules.base import Module, KeyedVector

class Softmax(Module):
    def __init__(self, x : Optional[Module] = None):
        super().__init__(inputs={
            "x": x
        })

    def check_dim(self, tensor: np.ndarray):
        if tensor.ndim != 2:
            raise ValueError(f"Dimension must be 2, current shape: {tensor.shape}")

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        x = inputs["x"]
        self.check_dim(x)
        maxes = np.max(x, axis=1, keepdims=True)
        shifted_logits = x - maxes
        exp_logits = np.exp(shifted_logits)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        x = inputs["x"]
        self.check_dim(x)
        value = self.value
        sums = (value * grad).sum(axis=1, keepdims=True)
        x_grad = (grad - sums) * value
        return KeyedVector({
            "x": x_grad
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        return KeyedVector()
