from typing import Union

import numpy as np

def to_numpy(value : Union[np.ndarray, float, int]) -> np.ndarray:
    if isinstance(value, (float, int)):
        return np.array(value)
    return value

def categorical_to_one_hot(tensor: np.ndarray) -> np.ndarray:
    min_ = tensor.min()
    max_ = tensor.max()
    eye_ = np.eye(max_-min_+1)
    shifted_indices = tensor.reshape(-1) - min_
    return np.take(eye_, shifted_indices, axis=0).reshape(tuple(tensor.shape) + (max_-min_+1,))
