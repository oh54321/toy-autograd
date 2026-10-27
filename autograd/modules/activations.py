from autograd.modules.base import Module, ScalarFunctionModule
import numpy as np
from typing import Dict

class TanhModule(ScalarFunctionModule):
    def __init__(self, operand: Module):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return np.tanh(inputs["operand"])

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        cosh = np.cosh(inputs["operand"])
        return {
            "operand" : (1 / cosh) ** 2
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"tanh({operand.expression()})"

class ReLUModule(ScalarFunctionModule):
    def __init__(self, operand: Module):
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
