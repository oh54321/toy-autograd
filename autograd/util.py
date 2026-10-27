from typing import Union

import numpy as np

def to_numpy(value : Union[np.ndarray, float, int]) -> np.ndarray:
    if isinstance(value, (float, int)):
        return np.array(value)
    return value
