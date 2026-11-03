from typing import List, Dict, Optional
from autograd.modules.base import Module
from autograd.vector import KeyedVector
import numpy as np

class Linear(Module):
    def __init__(
        self,
        input_dim : int,
        output_dim : int,
        inputs: Optional[List[Module]] = None,
        n_inputs: Optional[int] = None,
        include_bias: bool = True,
    ):
        std: float = 1 / np.sqrt(input_dim)
        parameters = {
            "weights" : np.random.normal(0, std, (input_dim, output_dim))
        }
        self.include_bias = include_bias
        self.input_dim = input_dim
        self.output_dim = output_dim
        if include_bias:
            parameters['bias'] = np.zeros(output_dim)
        if inputs is not None:
            input_dict = {
                f"input{idx}" : module
                for idx, module in enumerate(inputs)
            }
        elif n_inputs is not None:
            input_dict = {
                f"input{idx}" : None
                for idx in range(n_inputs)
            }
        else:
            input_dict = {
                "input0" : None
            }
        super().__init__(input_dict, parameters)

    @property
    def bias(self) -> np.ndarray:
        if self.include_bias:
            return self.parameters['bias']
        return np.zeros(self.output_dim)

    def tiled_bias(self, input_ : np.ndarray) -> np.ndarray:
        return np.tile(self.bias, (*input_.shape[:-1], 1))

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        total_input = sum(inputs.values())
        weights = self.parameters['weights']
        return total_input.dot(weights) + self.tiled_bias(total_input)

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        total_input = sum(inputs.values())
        batch_shape = total_input.shape[:-1]
        batch_n_dim = len(batch_shape)
        batch_shape_prod = int(np.prod(batch_shape))
        delta = np.eye(batch_shape_prod).reshape((*batch_shape, *batch_shape))
        d_inputs_mat = np.multiply.outer(delta, self.parameters['weights'])
        index_order = np.concatenate((
            np.arange(0, batch_n_dim),
            np.array([2 * batch_n_dim + 1]),
            np.arange(batch_n_dim, 2 * batch_n_dim),
            np.array([2 * batch_n_dim])
        ))
        d_inputs_mat = d_inputs_mat.transpose(index_order)
        return KeyedVector({
            name : d_inputs_mat
            for name in inputs
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        total_input = sum(inputs.values())
        d_input_dict = {
            "weights" : np.multiply.outer(total_input, np.eye(self.output_dim, self.output_dim)).swapaxes(-2, -3)
        }
        if self.include_bias:
            d_input_dict['bias'] = np.multiply.outer(np.ones(total_input.shape[:-1]), np.eye(self.output_dim))
        return KeyedVector(d_input_dict)
