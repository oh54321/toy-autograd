from __future__ import annotations

from typing import Dict, Hashable, ItemsView, Optional, Set, Union

import numpy as np

from autograd.util import to_numpy

ValueDictType = Dict[Hashable, Union[int, float, np.ndarray]]

class KeyedVector:
    def __init__(self, values: Optional[ValueDictType] = None):
        self._dict = self._process_dict(values)

    def _process_dict(self, dict_ : Optional[ValueDictType]) -> Dict[Hashable, np.ndarray]:
        if dict_ is None:
            return {}
        return {
            key : to_numpy(value)
            for key, value in dict_.items()
        }

    def reset(self):
        self._dict = {}

    def keys(self) -> Set[Hashable]:
        return self._dict.keys()

    def to_dict(self) -> Dict[Hashable, np.ndarray]:
        return self._dict

    def get(self, key: Hashable) -> Optional[np.ndarray]:
        if key in self._dict:
            return self._dict[key]
        return None

    def __getitem__(self, key: Hashable) -> np.ndarray:
        return self._dict[key]

    def _add(self, key1 : Optional[np.ndarray], key2 : Optional[np.ndarray]) -> np.ndarray:
        if key1 is None and key2 is None:
            raise ValueError("Both keys cannot be None!")
        if key1 is None:
            return key2
        if key2 is None:
            return key1
        return key1 + key2

    def __add__(self, other: KeyedVector):
        keys = self._dict.keys() | other._dict.keys()
        return KeyedVector(
            {
                key : self._add(self.get(key), other.get(key))
                for key in keys
            }
        )

    def __radd__(self, other: KeyedVector) -> KeyedVector:
        return self + other

    def __neg__(self) -> KeyedVector:
        return KeyedVector(
            {
                key : -value
                for key, value in self._dict.items()
            }
        )

    def __sub__(self, other : KeyedVector):
        return self + (-other)

    def __truediv__(self, scalar: float) -> KeyedVector:
        return KeyedVector(
            {
                key : value / scalar
                for key, value in self._dict.items()
            }
        )

    def __mul__(self, scalar: float) -> KeyedVector:
        return KeyedVector(
            {
                key : value * scalar
                for key, value in self._dict.items()
            }
        )

    def __rmul__(self, scalar: float) -> KeyedVector:
        return self * scalar

    def to_numpy(self) -> np.ndarray:
        sorted_keys = sorted(list(self._dict.keys()))
        return np.stack([self._dict[key] for key in sorted_keys])

    def __str__(self) -> str:
        return f"KeyedVector({self._dict})"

    def __repr__(self) -> str:
        return str(self)

    def items(self) -> ItemsView[Hashable, np.ndarray]:
        return self._dict.items()
