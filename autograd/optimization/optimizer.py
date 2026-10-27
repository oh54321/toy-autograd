import abc
from typing import List, Dict
from autograd.modules.base import Module


class Optimizer(abc.ABCMeta):
    def __init__(self, module: Module):
        self.module = module

    def forward(self, variables: Dict[str, float]):
        self.module.forward(variables)

    @abc.abstractmethod
    def step(self):
        gradient = self.module.backward()
        self.module.add_to_parameters(gradient.to_dict())

class GradientDescentOptimizer(abc.ABCMeta):
    def __init__(self, module: Module):
        self.module = module

    def forward(self, variables: Dict[str, float]):
        self.module.forward(variables)

    @abc.abstractmethod
    def step(self):
        gradient = self.module.backward()
        self.module.add_to_parameters(gradient.to_dict())
