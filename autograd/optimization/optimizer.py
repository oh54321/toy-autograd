import abc
import numpy as np
from autograd.modules.base import KeyedVector
from typing import Dict, Hashable
from autograd.modules.base import Module

class Optimizer(metaclass=abc.ABCMeta):
    def __init__(self, module: Module):
        self.module = module

    def forward(self, variables: Dict[str, np.ndarray]) -> np.ndarray:
        return self.module.forward(variables)

    @abc.abstractmethod
    def update_parameters(self, parameters: KeyedVector, gradient: KeyedVector) -> KeyedVector:
        raise NotImplementedError

    def _gradients_by_module(self, gradient: KeyedVector) -> Dict[int, KeyedVector]:
        gradients: Dict[int, Dict[Hashable, np.ndarray]] = {}
        for (module_id, parameter_name), value in gradient.items():
            gradients.setdefault(module_id, {})[parameter_name] = value
        return {
            module_id : KeyedVector(module_gradients)
            for module_id, module_gradients in gradients.items()
        }

    def step(self) -> None:
        gradient = self.module.backward()
        modules = {module.id : module for module in self.module.modules}
        for module_id, module_gradient in self._gradients_by_module(gradient).items():
            module = modules[module_id]
            module.set_parameters(self.update_parameters(module.parameters, module_gradient))

class GradientDescentOptimizer(Optimizer):
    def __init__(self, module: Module, learning_rate : float):
        self.learning_rate = learning_rate
        self.module = module

    def update_parameters(self, parameters: KeyedVector, gradient: KeyedVector) -> KeyedVector:
        return parameters - self.learning_rate * gradient
