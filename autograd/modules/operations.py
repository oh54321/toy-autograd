from typing import Dict, Tuple, List, Optional
import numpy as np
from autograd.modules.base import Module
from autograd.vector import KeyedVector

class Index(Module):
    def __init__(self, index : int, module : Optional[Module] = None):
        self.index = index  
        super().__init__({
            "x" : module
        })

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return inputs['x'][:, self.index]

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        input_grad = np.zeros(inputs["x"].shape)
        input_grad[:, self.index] = grad
        return KeyedVector(
            {
                "x": input_grad
            }
        )

    def d_parameters(self, inputs : Dict[str, np.ndarray], grad : np.ndarray) -> KeyedVector:
        return KeyedVector()

class Stack(Module):
    def __init__(
        self,
        modules : Optional[List[Optional[Module]]] = None,
        n_inputs : Optional[int] = None
    ):
        if modules is None:
            if n_inputs is None:
                raise ValueError("Must pass modules or n_inputs")
            modules_ = [None] * n_inputs

        else:
            modules_ = modules
        self.n_inputs = len(modules_)
        inputs = {
            f"input{idx}" : input_
            for idx, input_ in enumerate(modules_)
        }
        super().__init__(inputs)

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return np.stack(
            [inputs[f"input{idx}"] for idx in range(self.n_inputs)],
            axis=1
        )

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        return KeyedVector(
            {
                f"input{idx}": grad[:, idx]
                for idx in range(self.n_inputs)
            }
        )

    def d_parameters(self, inputs : Dict[str, np.ndarray], grad : np.ndarray) -> KeyedVector:
        return KeyedVector()


class Concat(Module):
    def __init__(
        self,
        modules : Optional[List[Optional[Module]]] = None,
        n_inputs : Optional[int] = None
    ):
        if modules is None:
            if n_inputs is None:
                raise ValueError("Must pass modules or n_inputs")
            modules_ = [None] * n_inputs

        else:
            modules_ = modules
        self.n_inputs = len(modules_)
        inputs = {
            f"input{idx}" : input_
            for idx, input_ in enumerate(modules_)
        }
        super().__init__(inputs)

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [inputs[f"input{idx}"] for idx in range(self.n_inputs)],
            axis=1
        )

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        total_length = 0
        grads = {}
        for idx in range(self.n_inputs):
            shape = inputs[f'input{idx}'].shape
            length = shape[1]
            input_grad = grad[:, total_length:total_length + length, ...]
            total_length += length
            grads[f"input{idx}"] = input_grad
        return KeyedVector(grads)

    def d_parameters(self, inputs : Dict[str, np.ndarray], grad : np.ndarray) -> KeyedVector:
        return KeyedVector()

class Reshape(Module):
    def __init__(self, shape : Tuple[int], module : Optional[Module] = None):
        self.shape = shape
        super().__init__({"x" : module})

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        input_ = inputs['x']
        batch_shape = input_.shape[0]
        return input_.reshape((batch_shape,) + tuple(self.shape))

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        return KeyedVector({
            "x": grad.reshape(inputs['x'].shape)
        })

    def d_parameters(self, inputs : Dict[str, np.ndarray], grad : np.ndarray) -> KeyedVector:
        return KeyedVector()

class Flatten(Reshape):
    def __init__(self, module : Optional[Module] = None):
        super().__init__(module=module, shape=(-1,))
