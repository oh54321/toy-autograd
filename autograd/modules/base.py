from __future__ import annotations

import abc
from typing import Callable, Union, List, TYPE_CHECKING, Set, Optional, Dict, Hashable, Tuple, Type
import numpy as np
from functools import cached_property
from autograd.vector import KeyedVector, ValueDictType
from autograd.util import to_numpy
if TYPE_CHECKING:
    from autograd.modules.arithmetic import (
        AdditionModule, 
        MultiplicationModule,
        DivisionModule,
        SubtractionModule,
        NegationModule,
        PowerModule,
        ExponentialModule,
        LogarithmModule
    )
    from autograd.modules.activations import (
        TanhModule,
        ReLUModule
    )
    from autograd.modules.scalars import Variable, Parameter

ModuleInputType = Union['Module', float, int, np.ndarray]
ScalarResult = Union[float, Dict[str, float]]
ScalarFn = Callable[[Dict[str, float], Dict[str, float]], ScalarResult]

class UnassignedError(Exception):
    pass

class NoValueError(Exception):
    pass


class Module(metaclass=abc.ABCMeta):
    # Makes `array * module` call Module.__rmul__ instead of numpy looping over the module.
    __array_ufunc__ = None

    def __init__(self, inputs: Dict[str, Module] = None, parameters: ValueDictType = None):
        self.inputs: Dict[str, Module] = inputs or {}
        self.id = id(self)
        self.value : Optional[np.ndarray] = None
        # Gradient of the final output (the module backward() was called on) w.r.t. this module.
        self.grad : Optional[np.ndarray] = None
        self.parameter_grads : Optional[KeyedVector] = None
        self.parameters = KeyedVector(parameters)

    def _add_modules(self, modules: List[Module], explored: Set[int]):
        if self.id in explored:
            return
        explored.add(self.id)
        for input_ in self.inputs.values():
            input_._add_modules(modules, explored)
        modules.append(self)

    @cached_property
    def modules(self) -> List[Module]:
        """All modules in the graph, ordered so every module comes after its inputs."""
        modules = []
        self._add_modules(modules, set())
        return modules

    def __getitem__(self, name: str) -> Module:
        return self.inputs[name]

    def has_variables(self) -> bool:
        return len(self.variables) > 0

    def assign_variables(self, variable_dict: ValueDictType):
        for name, value in variable_dict.items():
            value_ = to_numpy(value)
            for variable in self.variables.get(name, []):
                variable.assign_variables({name : value_})

    def _get_ids_to_variables(self) -> Dict[int, Variable]:
        variables: Dict[int, Variable] = {}
        for input_ in self.inputs.values():
            variables = variables | input_._get_ids_to_variables()
        return variables

    def _get_names_to_variables(self) -> Dict[str, List[Variable]]:
        ids_to_variables = self._get_ids_to_variables()
        names_to_variables = {}
        for _, variable in ids_to_variables.items():
            if variable.name not in names_to_variables:
                names_to_variables[variable.name] = []
            names_to_variables[variable.name].append(variable)
        return names_to_variables

    @cached_property
    def variables(self) -> Dict[str, List[Variable]]:
        return self._get_names_to_variables()

    def expression(self) -> str:
        class_name = self.__class__.__name__
        input_str = ", ".join([
            f"{name}={inp.expression()}"
            for name, inp in self.inputs.items()
        ])
        return f"{class_name}({input_str})"

    def _create_module(
        self,
        cls: Type[Module],
        inputs: List[ModuleInputType]
    ) -> Module:
        from autograd.modules.scalars import Constant
        modules = [
            inp if isinstance(inp, Module) else Constant(inp)
            for inp in inputs
        ]
        return cls(*modules)

    def __add__(self, other: ModuleInputType) -> AdditionModule:
        from autograd.modules.arithmetic import AdditionModule
        return self._create_module(AdditionModule, [self, other])

    def __mul__(self, other: ModuleInputType) -> MultiplicationModule:
        from autograd.modules.arithmetic import MultiplicationModule
        return self._create_module(MultiplicationModule, [self, other])

    def __truediv__(self, other: ModuleInputType) -> DivisionModule:
        from autograd.modules.arithmetic import DivisionModule
        return self._create_module(DivisionModule, [self, other])

    def __sub__(self, other: ModuleInputType) -> SubtractionModule:
        from autograd.modules.arithmetic import SubtractionModule
        return self._create_module(SubtractionModule, [self, other])

    def __rsub__(self, other: ModuleInputType) -> SubtractionModule:
        from autograd.modules.arithmetic import SubtractionModule
        return self._create_module(SubtractionModule, [other, self])

    def __rtruediv__(self, other: ModuleInputType) -> DivisionModule:
        from autograd.modules.arithmetic import DivisionModule
        return self._create_module(DivisionModule, [other, self])

    def __rmul__(self, other: ModuleInputType) -> MultiplicationModule:
        from autograd.modules.arithmetic import MultiplicationModule
        return self._create_module(MultiplicationModule, [other, self])

    def __radd__(self, other: ModuleInputType) -> AdditionModule:
        from autograd.modules.arithmetic import AdditionModule
        return self._create_module(AdditionModule, [other, self])

    def __pow__(self, other: ModuleInputType) -> PowerModule:
        from autograd.modules.arithmetic import PowerModule
        return self._create_module(PowerModule, [self, other])

    def __rpow__(self, other: ModuleInputType) -> PowerModule:
        from autograd.modules.arithmetic import PowerModule
        return self._create_module(PowerModule, [other, self])

    def __neg__(self) -> NegationModule:
        from autograd.modules.arithmetic import NegationModule
        return self._create_module(NegationModule, [self])

    def __repr__(self) -> str:
        return self.expression()

    def __str__(self) -> str:
        return self.expression()

    def exp(self) -> ExponentialModule:
        from autograd.modules.arithmetic import ExponentialModule
        return self._create_module(ExponentialModule, [self])

    def log(self) -> LogarithmModule:
        from autograd.modules.arithmetic import LogarithmModule
        return self._create_module(LogarithmModule, [self])

    def tanh(self) -> TanhModule:
        from autograd.modules.activations import TanhModule
        return self._create_module(TanhModule, [self])

    def relu(self) -> ReLUModule:
        from autograd.modules.activations import ReLUModule
        return self._create_module(ReLUModule, [self])

    def check_variables(self, variables: ValueDictType):
        for name in self.variables:
            if name not in variables:
                raise ValueError(f"Variable `{name}` must be assigned a value!")

    @abc.abstractmethod
    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    @abc.abstractmethod
    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        raise NotImplementedError

    @abc.abstractmethod
    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        raise NotImplementedError

    def _input_values(self) -> Dict[str, float]:
        return {
            name : input_.value
            for (name, input_) in self.inputs.items()
        }

    def forward(self, variables: ValueDictType) -> np.ndarray:
        self.check_variables(variables)
        self.assign_variables(variables)
        for module in self.modules:
            module.value = module.evaluate(module._input_values())
        return self.value

    def _accumulate_input_grads(self) -> None:
        jacobians = self.d_inputs(self._input_values())
        for name, jacobian in jacobians.items():
            input_module = self.inputs[name]
            input_module.grad = input_module.grad + np.tensordot(
                self.grad,
                jacobian,
                axes=self.grad.ndim
            )

    def _set_parameter_grads(self) -> None:
        jacobians = self.d_parameters(self._input_values())
        self.parameter_grads = KeyedVector({
            parameter_name : np.tensordot(
                self.grad,
                jacobian,
                axes=self.grad.ndim
            )
            for (parameter_name, jacobian) in jacobians.items()
        })

    def backward(self) -> KeyedVector:
        if self.value is None:
            raise NoValueError(
                f"{self.__class__.__name__} has no value; call forward() before backward()."
            )
        if self.value.ndim != 0:
            raise ValueError(
                f"backward() needs a scalar output, but {self.__class__.__name__} "
                f"has output shape {self.value.shape}."
            )
        for module in self.modules:
            module.grad = np.zeros(np.shape(module.value))
        self.grad = np.array(1.0)
        parameter_grads = {}
        for module in reversed(self.modules):
            module._accumulate_input_grads()
            module._set_parameter_grads()
            for name, grad in module.parameter_grads.items():
                parameter_grads[(module.id, name)] = grad
        return KeyedVector(parameter_grads)


class ScalarFunctionModule(Module):
    """A module defined by a function of plain numbers, applied elementwise.

    Inputs and parameters are broadcast to a common shape, the scalar methods are
    called once per element, and the results are assembled into arrays/Jacobians.
    """

    @abc.abstractmethod
    def evaluate_scalar(self, inputs: Dict[str, float], parameters: Dict[str, float]) -> float:
        raise NotImplementedError

    @abc.abstractmethod
    def d_inputs_scalar(
        self, inputs: Dict[str, float], parameters: Dict[str, float]
    ) -> Dict[str, float]:
        raise NotImplementedError

    @abc.abstractmethod
    def d_parameters_scalar(
        self, inputs: Dict[str, float], parameters: Dict[str, float]
    ) -> Dict[str, float]:
        raise NotImplementedError

    def _call_elementwise(
        self, scalar_fn: ScalarFn, inputs: Dict[str, np.ndarray]
    ) -> Tuple[Tuple[int, ...], Dict[Tuple[int, ...], ScalarResult]]:
        parameters = self.parameters.to_dict()
        arrays = np.broadcast_arrays(*inputs.values(), *parameters.values())
        input_arrays = dict(zip(inputs.keys(), arrays[:len(inputs)]))
        parameter_arrays = dict(zip(parameters.keys(), arrays[len(inputs):]))
        shape = arrays[0].shape
        results = {}
        for index in np.ndindex(shape):
            results[index] = scalar_fn(
                {name: array[index].item() for name, array in input_arrays.items()},
                {name: array[index].item() for name, array in parameter_arrays.items()},
            )
        return shape, results

    def _broadcast_jacobian(self, partial: np.ndarray, input_shape: Tuple[int, ...]) -> np.ndarray:
        """Expand elementwise partials (shaped like the output) into a full Jacobian of shape
        output_shape + input_shape, for an input that was broadcast up to the output's shape."""
        output_shape = partial.shape
        input_size = int(np.prod(input_shape))
        source_index = np.broadcast_to(np.arange(input_size).reshape(input_shape), output_shape)
        mask = source_index[..., None] == np.arange(input_size)
        jacobian = partial[..., None] * mask
        return jacobian.reshape(output_shape + tuple(input_shape))

    def _jacobians(
        self,
        shape: Tuple[int, ...],
        results: Dict[Tuple[int, ...], Dict[str, float]],
        original_shapes: Dict[str, Tuple[int, ...]],
    ) -> KeyedVector:
        jacobians = {}
        for name, original_shape in original_shapes.items():
            partial = np.empty(shape)
            for index, partials in results.items():
                partial[index] = partials[name]
            jacobians[name] = self._broadcast_jacobian(partial, original_shape)
        return KeyedVector(jacobians)

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        shape, results = self._call_elementwise(self.evaluate_scalar, inputs)
        output = np.empty(shape)
        for index, value in results.items():
            output[index] = value
        return output

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        shape, results = self._call_elementwise(self.d_inputs_scalar, inputs)
        return self._jacobians(shape, results, {name: np.shape(value) for name, value in inputs.items()})

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        shape, results = self._call_elementwise(self.d_parameters_scalar, inputs)
        parameter_shapes = {name: np.shape(value) for name, value in self.parameters.items()}
        return self._jacobians(shape, results, parameter_shapes)
