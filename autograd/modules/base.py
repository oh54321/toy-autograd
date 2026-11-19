from __future__ import annotations

import abc
from typing import Callable, Union, List, TYPE_CHECKING, Set, Optional, Dict, Tuple, Type
import numpy as np
from pathlib import Path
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
        Tanh,
        ReLU
    )
    from autograd.modules.scalars import Variable
    from autograd.modules.composition import FoldedModule

ModuleInputType = Union['Module', float, int, np.ndarray]
ScalarValueFn = Callable[[Dict[str, float], Dict[str, float]], float]
ScalarPartialsFn = Callable[[Dict[str, float], Dict[str, float]], Dict[str, float]]

class UnassignedError(Exception):
    pass

class NoValueError(Exception):
    pass

class MissingInputError(Exception):
    pass

class Module(metaclass=abc.ABCMeta):
    __array_ufunc__ = None

    def __init__(
        self,
        inputs: Optional[Dict[str, Optional[Module]]] = None,
        parameters: Optional[ValueDictType] = None
    ):
        self.inputs: Dict[str, Module] = inputs or {}
        self.id = id(self)
        self.value : Optional[np.ndarray] = None
        self.grad : Optional[np.ndarray] = None
        self.parameter_grads : Optional[KeyedVector] = None
        self.parameters = KeyedVector(parameters)

    def set_parameters(self, parameters : KeyedVector) -> None:
        for name, value in parameters.items():
            current = self.parameters[name]
            if np.shape(value) != current.shape:
                raise ValueError(
                    f"Parameter `{name}` has shape {current.shape}, but got shape {np.shape(value)}"
                )
            current[...] = value

    def set_input(self, name : str, input_ : Optional[Module]):
        self.inputs[name] = input_

    def missing_inputs(self) -> List[str]:
        return [name for name, module in self.inputs.items() if module is None]

    def has_all_inputs(self) -> bool:
        return len(self.missing_inputs()) == 0

    def input_items(self, raise_errors : bool = True) -> List[Tuple[str, Module]]:
        inputs = []
        for name, input_ in self.inputs.items():
            if input_ is None:
                if raise_errors:
                    raise MissingInputError(f"Module needs input '{name}'")
                continue
            inputs.append((name, input_))
        return inputs

    def input_modules(self, raise_errors : bool = True) -> List[Module]:
        return [module for _, module in self.input_items(raise_errors)]

    def _add_modules(self, modules: List[Module], explored: Set[int]):
        if self.id in explored:
            return
        explored.add(self.id)
        for input_ in self.input_modules(raise_errors=False):
            input_._add_modules(modules, explored)
        modules.append(self)

    @property
    def modules(self) -> List[Module]:
        modules = []
        self._add_modules(modules, set())
        return modules

    def __getitem__(self, name: str) -> Module:
        return self.inputs[name]

    def has_variables(self) -> bool:
        return len(self.variables) > 0

    def assign_variables(self, variable_dict: ValueDictType):
        variables = self.variables
        for name, value in variable_dict.items():
            value_ = to_numpy(value)
            for variable in variables.get(name, []):
                variable.assign_variables({name : value_})

    @property
    def variables(self) -> Dict[str, List[Variable]]:
        from autograd.modules.scalars import Variable
        names_to_variables: Dict[str, List[Variable]] = {}
        for module in self.modules:
            if isinstance(module, Variable):
                names_to_variables.setdefault(module.name, []).append(module)
        return names_to_variables

    def check_inputs(self) -> None:
        for module in self.modules:
            missing = module.missing_inputs()
            if missing:
                raise MissingInputError(
                    f"{module.__class__.__name__} needs inputs {missing}"
                )

    def _sub_expression(self, input_ : Optional[Module]) -> str:
        if input_ is None:
            return "None"
        return input_.expression()

    def expression(self) -> str:
        class_name = self.__class__.__name__
        input_str = ", ".join([
            f"{name}={self._sub_expression(input_)}"
            for name, input_ in self.inputs.items()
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

    def tanh(self) -> Tanh:
        from autograd.modules.activations import Tanh
        return self._create_module(Tanh, [self])

    def relu(self) -> ReLU:
        from autograd.modules.activations import ReLU
        return self._create_module(ReLU, [self])

    def check_variables(self, variables: ValueDictType):
        for name in self.variables:
            if name not in variables:
                raise ValueError(f"Variable `{name}` must be assigned a value!")

    @abc.abstractmethod
    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    @abc.abstractmethod
    def d_inputs(self, inputs : Dict[str, np.ndarray], grad : np.ndarray) -> KeyedVector:
        raise NotImplementedError

    @abc.abstractmethod
    def d_parameters(self, inputs : Dict[str, np.ndarray], grad : np.ndarray) -> KeyedVector:
        raise NotImplementedError

    def _input_values(self) -> Dict[str, np.ndarray]:
        return {
            name : input_.value
            for (name, input_) in self.inputs.items()
        }

    def _create_one_variable_map(self, x : np.ndarray) -> ValueDictType:
        if len(self.variables) != 1:
            raise ValueError(f"Must have one variable to pass in array, variables: {self.variables.keys()}")
        name = list(self.variables)[0]
        return {name : x}

    def forward(self, variables: Union[ValueDictType, np.ndarray]) -> np.ndarray:
        if isinstance(variables, np.ndarray):
            variables_ = self._create_one_variable_map(variables)
        else:
            variables_ = variables
        self.check_inputs()
        self.check_variables(variables_)
        self.assign_variables(variables_)
        for module in self.modules:
            module.value = module.evaluate(module._input_values())
        return self.value

    def _accumulate_input_grads(self) -> None:
        input_grads = self.d_inputs(self._input_values(), self.grad)
        for name, input_grad in input_grads.items():
            input_module = self.inputs[name]
            input_module.grad = input_module.grad + input_grad

    def _set_parameter_grads(self) -> None:
        self.parameter_grads = self.d_parameters(self._input_values(), self.grad)

    def _backpropagate(self) -> None:
        self._accumulate_input_grads()
        self._set_parameter_grads()

    def fold(self, names : Optional[Dict[str, str]] = None, single_input: bool = False) -> FoldedModule:
        from autograd.modules.composition import SingleInputFoldedModule, FoldedModule
        if single_input:
            return SingleInputFoldedModule(self)
        return FoldedModule(self, names)

    def backward(self, seed : Optional[np.ndarray] = None) -> KeyedVector:
        if self.value is None:
            raise NoValueError(
                f"{self.__class__.__name__} has no value; call forward() before backward()."
            )
        if seed is None:
            if self.value.size != 1:
                raise ValueError(
                    f"backward() without a seed needs a single-element output, but "
                    f"{self.__class__.__name__} has output shape {self.value.shape}."
                )
            seed = np.ones(self.value.shape)
        elif np.shape(seed) != self.value.shape:
            raise ValueError(
                f"seed has shape {np.shape(seed)}, but {self.__class__.__name__} "
                f"has output shape {self.value.shape}."
            )
        for module in self.modules:
            module.grad = np.zeros(np.shape(module.value))
        self.grad = np.asarray(seed, dtype=float)
        parameter_grads = {}
        for module in reversed(self.modules):
            module._backpropagate()
            for name, grad in module.parameter_grads.items():
                parameter_grads[(module.id, name)] = grad
        return KeyedVector(parameter_grads)

    def _own_named_parameters(self) -> Dict[str, np.ndarray]:
        return {
            str(name) : value
            for name, value in self.parameters.items()
        }

    def _named_parameters(self) -> Dict[str, np.ndarray]:
        named_parameters = {}
        for index, module in enumerate(self.modules):
            for name, value in module._own_named_parameters().items():
                named_parameters[f"{index}.{name}"] = value
        return named_parameters

    def save_parameters(self, path : Union[str, Path]) -> None:
        with open(path, "wb") as file:
            np.savez(file, **self._named_parameters())

    def load_parameters(self, path : Union[str, Path]) -> None:
        named_parameters = self._named_parameters()
        with np.load(path) as saved:
            saved_names = set(saved.files)
            missing = named_parameters.keys() - saved_names
            unexpected = saved_names - named_parameters.keys()
            if missing or unexpected:
                raise ValueError(
                    f"Saved parameters don't match module; missing: {sorted(missing)}, "
                    f"unexpected: {sorted(unexpected)}"
                )
            for name, value in named_parameters.items():
                if saved[name].shape != value.shape:
                    raise ValueError(
                        f"Parameter `{name}` has shape {value.shape}, but saved shape is {saved[name].shape}"
                    )
                value[...] = saved[name]


class ScalarFunctionModule(Module):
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
        self,
        scalar_fn: Union[ScalarValueFn, ScalarPartialsFn],
        inputs: Dict[str, np.ndarray]
    ) -> np.ndarray:
        parameters = self.parameters.to_dict()
        input_names = list(inputs)
        parameter_names = list(parameters)
        n_inputs = len(input_names)

        def call(*values: float) -> Union[float, Dict[str, float]]:
            return scalar_fn(
                dict(zip(input_names, values[:n_inputs])),
                dict(zip(parameter_names, values[n_inputs:])),
            )

        elementwise_fn = np.frompyfunc(call, n_inputs + len(parameter_names), 1)
        return np.asarray(elementwise_fn(*inputs.values(), *parameters.values()), dtype=object)

    def _partial(self, results: np.ndarray, name: str) -> np.ndarray:
        select = np.frompyfunc(lambda partials : partials[name], 1, 1)
        return np.asarray(select(results), dtype=float)

    def _unbroadcast(self, value : np.ndarray, shape : Tuple[int, ...]) -> np.ndarray:
        n_extra_axes = value.ndim - len(shape)
        summed = value.sum(axis=tuple(range(n_extra_axes)))
        broadcast_axes = tuple(
            axis for axis, size in enumerate(shape)
            if size == 1 and summed.shape[axis] != 1
        )
        return summed.sum(axis=broadcast_axes, keepdims=True).reshape(shape)

    def _chain_partials(
        self,
        results: np.ndarray,
        original_shapes: Dict[str, Tuple[int, ...]],
        grad: np.ndarray
    ) -> KeyedVector:
        return KeyedVector({
            name : self._unbroadcast(grad * self._partial(results, name), original_shape)
            for name, original_shape in original_shapes.items()
        })

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(self._call_elementwise(self.evaluate_scalar, inputs), dtype=float)

    def d_inputs(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        results = self._call_elementwise(self.d_inputs_scalar, inputs)
        input_shapes = {name: np.shape(value) for name, value in inputs.items()}
        return self._chain_partials(results, input_shapes, grad)

    def d_parameters(self, inputs: Dict[str, np.ndarray], grad: np.ndarray) -> KeyedVector:
        parameter_shapes = {name: np.shape(value) for name, value in self.parameters.items()}
        if not parameter_shapes:
            return KeyedVector()
        results = self._call_elementwise(self.d_parameters_scalar, inputs)
        return self._chain_partials(results, parameter_shapes, grad)
