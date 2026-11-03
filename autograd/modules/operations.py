import abc
from typing import Dict, Tuple, List, Optional
import numpy as np
from autograd.modules.base import Module
from autograd.vector import KeyedVector
from autograd.util import multidim_eye, one_hot

def _numbered_inputs(
    class_name : str,
    modules : Optional[List[Optional[Module]]],
    n_inputs : Optional[int]
) -> Dict[str, Optional[Module]]:
    if modules is None:
        if n_inputs is None:
            raise ValueError(f"{class_name} needs either `modules` or `n_inputs`")
        modules = [None] * n_inputs
    elif n_inputs is not None and n_inputs != len(modules):
        raise ValueError(
            f"{class_name} got {len(modules)} modules but n_inputs={n_inputs}"
        )
    if len(modules) == 0:
        raise ValueError(f"{class_name} needs at least one input")
    return {
        f"input{idx}" : module
        for idx, module in enumerate(modules)
    }

class Index(Module):
    def __init__(self, index : int, module : Optional[Module] = None):
        self.index = index
        super().__init__({
            f"input" : module
        })

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return inputs['input'][self.index]

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        eye = multidim_eye(self.value.shape)
        vec = one_hot(self.index, inputs["input"].shape[0])
        grad = np.multiply.outer(vec, eye)
        grad = np.moveaxis(grad, 0, len(self.value.shape))
        return KeyedVector({"input" : grad})

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()


class Stack(Module):
    def __init__(
        self,
        modules : Optional[List[Optional[Module]]] = None,
        n_inputs : Optional[int] = None
    ):
        inputs = _numbered_inputs("Stack", modules, n_inputs)
        self.n_inputs = len(inputs)
        super().__init__(inputs)

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([inputs[f"input{idx}"] for idx in range(self.n_inputs)])

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        shape = inputs['input0'].shape
        tensor_eye = multidim_eye(shape)
        eye = np.eye(len(inputs))
        grad_map = {}
        for idx, one_hot_vector in enumerate(eye):
            grad = np.multiply.outer(tensor_eye, one_hot_vector)
            idx_order = np.concatenate([
                np.array([2*len(shape)]),
                np.arange(2*len(shape))
            ])
            grad = grad.transpose(idx_order)
            grad_map[f'input{idx}'] = grad
        return KeyedVector(grad_map)

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

class Concat(Module):
    def __init__(
        self,
        modules : Optional[List[Optional[Module]]] = None,
        axis : int = 0,
        n_inputs : Optional[int] = None
    ):
        inputs = _numbered_inputs("Concat", modules, n_inputs)
        self.n_inputs = len(inputs)
        self.axis = axis
        super().__init__(inputs)

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([inputs[f"input{idx}"] for idx in range(self.n_inputs)], axis=self.axis)

    def _construct_gradient(self, inputs: Dict[str, np.ndarray], idx : int) -> np.ndarray:
        tensors = []
        input_shape = inputs[f"input{idx}"].shape
        for input_idx in range(len(inputs)):
            input_ = inputs[f'input{input_idx}']
            if input_idx == idx:
                tensors.append(multidim_eye(input_shape))
            else:
                tensors.append(np.zeros((*input_.shape, *input_shape)))
        axis = self.axis
        while axis < 0:
            axis += len(input_shape)
        return np.concatenate(tensors, axis=axis)

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector({
            f"input{idx}" : self._construct_gradient(inputs, idx)
            for idx in range(self.n_inputs)
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

class Reshape(Module):
    def __init__(self, shape : Tuple[int], module : Optional[Module] = None):
        self.shape = shape
        super().__init__({"input" : module})

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return inputs['input'].reshape(self.shape)

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        input_ = inputs['input']
        input_shape = input_.shape
        input_unique = np.arange(np.prod(input_shape)).reshape(input_shape)
        output_unique = input_unique.reshape(self.shape)
        grad = np.equal.outer(output_unique, input_unique)
        return KeyedVector({"input" : grad})

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

class Flatten(Reshape):
    def __init__(self, module : Optional[Module] = None):
        super().__init__(module=module, shape=(-1,))
