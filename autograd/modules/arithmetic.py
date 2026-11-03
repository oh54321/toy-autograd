from typing import Dict
import numpy as np
from autograd.modules.base import Module, ScalarFunctionModule, Optional


class Identity(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return inputs['operand']

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            'operand' : 1.0
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

class AdditionModule(ScalarFunctionModule):
    def __init__(self, left: Optional[Module] = None, right: Optional[Module] = None):
        super().__init__(
            inputs={"left": left, "right": right}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return inputs['left'] + inputs['right']

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            'left' : 1.0,
            'right' : 1.0
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        left_str = self._add_parens(self.inputs["left"])
        right_str = self._add_parens(self.inputs["right"])
        return f"{left_str} + {right_str}"

    def _should_use_parens(self, other: Module) -> bool:
        if isinstance(other, NegationModule):
            return True
        return False

    def _add_parens(self, other: Module) -> str:
        if self._should_use_parens(other):
            return f"({other.expression()})"
        return other.expression()

class SubtractionModule(ScalarFunctionModule):
    def __init__(self, left: Optional[Module] = None, right: Optional[Module] = None):
        super().__init__(
            inputs={"left": left, "right": right}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return inputs['left'] - inputs['right']

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            'left' : 1.0,
            'right' : -1.0
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def _should_use_parens(self, other: Module, is_right: bool = False) -> bool:
        if isinstance(other, NegationModule):
            return True
        if is_right and isinstance(other, (AdditionModule, SubtractionModule)):
            return True
        return False

    def _add_parens(self, other: Module, is_right: bool = False) -> str:
        if self._should_use_parens(other, is_right):
            return f"({other.expression()})"
        return other.expression()

    def expression(self) -> str:
        left_str = self._add_parens(self.inputs["left"])
        right_str = self._add_parens(self.inputs["right"], is_right=True)
        return f"{left_str} - {right_str}"

class MultiplicationModule(ScalarFunctionModule):
    def __init__(self, left: Optional[Module] = None, right: Optional[Module] = None):
        super().__init__(
            inputs={"left": left, "right": right}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return inputs['left'] * inputs['right']

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            'left' : inputs['right'],
            'right' : inputs['left']
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def _should_use_parens(self, other: Module) -> bool:
        if isinstance(other, AdditionModule):
            return True
        if isinstance(other, SubtractionModule):
            return True
        if isinstance(other, DivisionModule):
            return True
        if isinstance(other, NegationModule):
            return True
        return False

    def _add_parens(self, other: Module) -> str:
        if self._should_use_parens(other):
            return f"({other.expression()})"
        return other.expression()

    def expression(self) -> str:
        left_str = self._add_parens(self.inputs["left"])
        right_str = self._add_parens(self.inputs["right"])
        return f"{left_str} * {right_str}"

class DivisionModule(ScalarFunctionModule):
    def __init__(self, numerator: Optional[Module] = None, denominator: Optional[Module] = None):
        super().__init__(
            inputs={"numerator": numerator, "denominator": denominator}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return inputs['numerator'] / inputs['denominator']

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        (l, r) = (inputs['numerator'], inputs['denominator'])
        return {
            'numerator' : 1 / r,
            'denominator' : -l / (r**2)
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def _should_use_parens(self, other: Module) -> bool:
        if isinstance(other, AdditionModule):
            return True
        if isinstance(other, SubtractionModule):
            return True
        if isinstance(other, MultiplicationModule):
            return True
        if isinstance(other, DivisionModule):
            return True
        return False

    def _add_parens(self, other: Module) -> str:
        if self._should_use_parens(other):
            return f"({other.expression()})"
        return other.expression()

    def expression(self) -> str:
        numerator_str = self._add_parens(self.inputs["numerator"])
        denominator_str = self._add_parens(self.inputs["denominator"])
        return f"{numerator_str} / {denominator_str}"

class NegationModule(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return -inputs['operand']

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            'operand' : -1.0
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def _should_use_parens(self, other: Module) -> bool:
        if isinstance(other, AdditionModule):
            return True
        if isinstance(other, SubtractionModule):
            return True
        if isinstance(other, MultiplicationModule):
            return True
        if isinstance(other, DivisionModule):
            return True
        if isinstance(other, NegationModule):
            return True
        return False

    def expression(self) -> str:
        operand_str = self._add_parens(self.inputs["operand"])
        return f"-{operand_str}"

    def _add_parens(self, other: Module) -> str:
        if self._should_use_parens(other):
            return f"({other.expression()})"
        return other.expression()

class PowerModule(ScalarFunctionModule):
    def __init__(self, base: Optional[Module] = None, exponent: Optional[Module] = None):
        super().__init__(
            inputs={"base": base, "exponent": exponent}
        )

    def _check_values(self, b : float, x : float):
        if b <= 0:
            raise ValueError(f"Base must be >0, received {b}")

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        b, x = (inputs["base"], inputs["exponent"])
        self._check_values(b, x)
        return b ** x

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        b, x = (inputs["base"], inputs["exponent"])
        self._check_values(b, x)
        return {
            "base" : x * (b ** (x-1)),
            "exponent" : np.log(b) * (b ** x),
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        base = self.inputs["base"]
        exponent = self.inputs["exponent"]
        return f"({base.expression()}) ** ({exponent.expression()})"

class ExponentialModule(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return np.exp(inputs["operand"])

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            "operand" : np.exp(inputs["operand"])
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"exp({operand.expression()})"

class LogarithmModule(ScalarFunctionModule):
    def __init__(self, operand: Optional[Module] = None):
        super().__init__(
            inputs={"operand": operand}
        )

    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        return np.log(inputs["operand"])

    def d_inputs_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {
            "operand" : 1 / inputs["operand"]
        }

    def d_parameters_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> Dict[str, float]:
        return {}

    def expression(self) -> str:
        operand = self.inputs["operand"]
        return f"log({operand.expression()})"
