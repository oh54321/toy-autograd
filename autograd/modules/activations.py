import math
from autograd.modules.base import Module, ScalarFunctionModule
import numpy as np
from typing import Dict, Optional

class Tanh(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None, temperature : float = 1.0):
        super().__init__(
            inputs={"operand": operand}
        )
        self.temperature = temperature

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return np.tanh(inputs["operand"] / self.temperature)

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        cosh = np.cosh(inputs["operand"] / self.temperature)
        return {
            "operand" : (1 / cosh) ** 2 / self.temperature
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"tanh({operand.expression()})"

class Sigmoid(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None, temperature : float = 1.0):
        super().__init__(
            inputs={"operand": operand}
        )
        self.temperature = temperature

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        x = inputs["operand"] / self.temperature
        return 1 / (1 + np.exp(-x))

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        p = self.evaluate_scalar(inputs, parameters)
        return {
            "operand" : p * (1 - p) / self.temperature
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"sigmoid({operand.expression()})"

class ReLU(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return max(inputs["operand"], 0.0)

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        x = inputs["operand"]
        if x < 0:
            return {
                "operand" : 0.0
            }
        if x == 0:
            return {
                "operand" : 0.5
            }
        return {
            "operand" : 1.0
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"relu({operand.expression()})"

class GELU(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        x = inputs["operand"]
        return x * 0.5 * (1 + math.erf(x / math.sqrt(2)))

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        x = inputs["operand"]
        cdf = 0.5 * (1 + math.erf(x / math.sqrt(2)))
        pdf = math.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
        return {
            "operand" : cdf + x * pdf
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"gelu({operand.expression()})"
