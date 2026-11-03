from __future__ import annotations

from typing import Optional, Dict, Union
from autograd.modules.base import Module
from autograd.util import to_numpy
from autograd.vector import KeyedVector, ValueDictType
import numpy as np

class UnassignedError(Exception):
    pass

class Constant(Module):
    def __init__(self, value: Union[float, int, np.ndarray]):
        super().__init__()
        self.value = to_numpy(value)

    def d_inputs(self, _: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

    def d_parameters(self, _: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

    def expression(self) -> str:
        if len(self.value.shape) == 0:
            value_float = float(self.value)
            if value_float < 0:
                return f"(-{abs(value_float):.4g})"
            return f"{value_float:.4g}"
        return str(self.value)

    def evaluate(self, _: Dict[str, np.ndarray]) -> np.ndarray:
        return self.value

class Variable(Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.folded_by : Optional[Module] = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Variable):
            return False
        return self.name == other.name

    def d_inputs(self, _: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

    def d_parameters(self, _: Dict[str, np.ndarray]) -> KeyedVector:
        return KeyedVector()

    def expression(self) -> str:
        return self.name

    def _get_ids_to_variables(self) -> Dict[int, Variable]:
        return {self.id: self}

    def assign_variables(self, variable_dict: ValueDictType) -> None:
        self.value = to_numpy(variable_dict[self.name])

    def evaluate(self, _: Dict[str, np.ndarray]) -> np.ndarray:
        if self.value is None:
            raise UnassignedError(f"Variable '{self.name}' is unassigned!")
        return self.value
