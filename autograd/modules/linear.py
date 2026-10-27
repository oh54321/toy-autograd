from typing import List, Dict
from autograd.modules.base import Module
from autograd.modules.scalars import Parameter
import numpy as np

class Linear(Module):
    def __init__(
        self,
        inputs: List[Module],
        include_bias: float = True
    ) -> None:
        input_dict = {}
        for idx, input_ in enumerate(inputs):
            input_dict[f'input{idx}'] = input_
            input_dict[f'param{idx}'] = Parameter(0)
        if include_bias:
            input_dict[f'bias'] = Parameter(0)
        self.include_bias = include_bias
        self.dim = len(inputs)
        super().__init__(inputs=inputs)

    def evaluate(self, inputs: Dict[str, float]) -> float:
        total = sum([
            inputs[f'param{idx}'] * inputs[f'input{idx}']
            for idx in range(self.dim)
        ])
        if self.include_bias:
            total += inputs['bias']
        return total
