from typing import Dict, Optional
import numpy as np
from autograd.modules.base import Module, KeyedVector


class MSELoss(Module):
    def __init__(self, x : Optional[Module] = None, y : Optional[Module] = None):
        super().__init__(inputs={
            "x": x,
            "y": y
        })

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        x, y = inputs["x"], inputs["y"]
        return np.mean((y - x) ** 2)

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        x, y = inputs["x"], inputs["y"]
        n = np.prod(x.shape)
        return KeyedVector({
            "x" : 2 * grad * (x-y)/n,
            "y" : 2 * grad * (y-x)/n
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        return KeyedVector()

class CrossEntropyLoss(Module):
    EPS = 1e-12

    def __init__(self, x : Optional[Module] = None, y : Optional[Module] = None):
        super().__init__(inputs={
            "x": x,
            "y": y
        })

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        x, y = np.clip(inputs["x"], self.EPS, None), inputs["y"]
        n_batches = x.shape[0]
        return -np.sum(y * np.log(x)) / n_batches

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        x, y = np.clip(inputs["x"], self.EPS, None), inputs["y"]
        n_batches = x.shape[0]
        return KeyedVector({
            "x" : -grad * (1/n_batches) * y/x,
            "y" : -grad * (1/n_batches) * np.log(x)
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        return KeyedVector()
