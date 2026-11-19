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
            parameters['bias'] = np.random.normal(0, std, output_dim)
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

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        weights = self.parameters['weights']
        input_grad = grad @ weights.T
        return KeyedVector({
            name : input_grad
            for name in inputs
        })

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        input_batched = sum(inputs.values()).reshape((-1, self.input_dim))
        grad_batched = grad.reshape((-1, self.output_dim))
        weights_grad = input_batched.T @ grad_batched
        if not self.include_bias:
            return KeyedVector({
                "weights" : weights_grad
            })
        bias_grad = grad_batched.sum(axis=0)
        return KeyedVector({
            "weights" : weights_grad,
            "bias" : bias_grad
        })
