from typing import Union, Tuple

import numpy as np

def to_numpy(value : Union[np.ndarray, float, int]) -> np.ndarray:
    if isinstance(value, (float, int)):
        return np.array(value)
    return value

def multidim_eye(shape: Tuple[int]) -> np.ndarray:
    unique_elements = np.arange(np.prod(shape)).reshape(shape)
    return np.equal.outer(unique_elements, unique_elements)

def one_hot(k : int, n : int) -> np.ndarray:
    return np.eye(n)[k]
