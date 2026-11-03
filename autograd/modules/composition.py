import re
import abc
from typing import Callable, Union, List, TYPE_CHECKING, Set, Optional, Dict, Hashable, Tuple, Type
import numpy as np
from autograd.vector import KeyedVector, ValueDictType
from autograd.modules.base import Module, ScalarFunctionModule, Optional
from autograd.modules.scalars import Variable
from autograd.modules.arithmetic import Identity
from collections import deque


class ComposedModule(Module):
    def __init__(
        self,
        inputs: Dict[str, Optional[Module]] = None
    ):
        super().__init__(inputs)
        self._jacobian_cache : Optional[Tuple[KeyedVector, KeyedVector]] = None
        self.set_module_and_params()

    def set_parameters(self, parameters : KeyedVector):
        self.parameters = parameters
        for submodule_id, module_parameters in self.parameters_by_submodule():
            submodule = self.submodules[submodule_id]
            submodule.set_parameters(module_parameters)

    def parameters_by_submodule(self) -> Dict[str, KeyedVector]:
        parameters = {}
        for (submodule_id, parameter_id), value in parameters.items():
            if submodule_id not in parameters:
                parameters[submodule_id] = {}
            parameters[submodule_id][parameter_id] = value
        return {
            key : KeyedVector(value)
            for key, value in parameters
        }

    def _marked_inputs(self) -> Dict[str, Module]:
        variables = {}
        for name in self.inputs:
            variable = Variable(name)
            variable.folded_by = self
            variables[name] = variable
        return variables

    def set_module_and_params(self):
        self.network_variables = self._marked_inputs()
        variable_ids = {id(var) for var in self.network_variables.values()}
        self.network = self.build_network(self.network_variables)
        self.submodules = {
            id(submodule) : submodule
            for submodule in self.module.modules
            if id(submodule) not in variable_ids
        }
        parameters = {}
        for submodule_id, submodule in self.submodules.items():
            parameters.update({
                (submodule_id, parameter_id) : parameter
                for parameter_id, parameter in submodule.parameters.items()
            })
        self.parameters = KeyedVector(parameters)

    @abc.abstractmethod
    def build_network(self, inputs: Dict[str, Optional[Module]]) -> Module:
        raise NotImplementedError

    def evaluate(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        self._jacobian_cache = None
        return self.network.forward(inputs)

    def _compute_jacobians(self) -> Tuple[KeyedVector, KeyedVector]:
        output_shape = self.network.value.shape
        input_rows = {name : [] for name in self.network_variables}
        parameter_rows = {}
        for index in np.ndindex(output_shape):
            seed = np.zeros(output_shape)
            seed[index] = 1.0
            parameter_grads = self.network.backward(seed)
            for name, variable in self.network_variables.items():
                input_rows[name].append(variable.grad)
            for key, grad in parameter_grads.items():
                parameter_rows.setdefault(key, []).append(grad)

        def _stack(rows : List[np.ndarray]) -> np.ndarray:
            return np.stack(rows).reshape(output_shape + rows[0].shape)

        return (
            KeyedVector({name : _stack(rows) for name, rows in input_rows.items()}),
            KeyedVector({key : _stack(rows) for key, rows in parameter_rows.items()}),
        )

    def _jacobians(self) -> Tuple[KeyedVector, KeyedVector]:
        if self._jacobian_cache is None:
            self._jacobian_cache = self._compute_jacobians()
        return self._jacobian_cache

    def d_inputs(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return self._jacobians()[0]

    def d_parameters(self, inputs: Dict[str, np.ndarray]) -> KeyedVector:
        return self._jacobians()[1]


class FoldedModule(ComposedModule):
    VARIABLE_PREFIX = "_variable_"

    def __init__(self, module : Module, names : Optional[Dict[str, str]] = None):
        self.module = self._replace_variable(module)
        network_inputs, network_variables = self.get_inputs_and_variables(module)
        self.folded_network_inputs = self._replace_keys(network_inputs, names)
        self.folded_network_variables = network_variables
        super().__init__(self._get_module_inputs())

    def _replace_variable(self, module : Module) -> Module:
        if isinstance(module, Variable):
            return Identity(module)
        return module

    def _get_module_inputs(self) -> Dict[str, Optional[Module]]:
        module_inputs = {
            input_ : None
            for input_ in self.folded_network_inputs
        }
        for variable_name, parent_list in self.folded_network_variables.items():
            name, parent = parent_list[0]
            module_inputs[f"{self.VARIABLE_PREFIX}{variable_name}"] = parent[name]
        return module_inputs

    def _replace_keys(
        self,
        network_inputs : Dict[str, Tuple[str, Module]],
        key_replacements : Optional[Dict[str, str]] = None
    ) -> Dict[str, List[Tuple[str, Module]]]:
        if key_replacements is None:
            key_replacements_ = {}
        else:
            key_replacements_ = key_replacements
        new_network_inputs = {}
        for key, value in network_inputs.items():
            new_key = key_replacements_.get(key, key) 
            if new_key not in new_network_inputs:
                new_network_inputs[new_key] = []
            new_network_inputs[new_key].append(value)
        return new_network_inputs

    def _get_inputs_and_variables_helper(
        self,
        module : Module,
        explored : Set[int],
        prefix : deque,
        inputs : Dict[str, Tuple[str, Module]],
        variables : Dict[str, List[Tuple[str, Module]]]
    ):
        for name, input_ in module.inputs.items():
            prefix.append(name)
            if input_ is None:
                input_name = "__".join([node for node in prefix])
                inputs[input_name] = (name, module)
            elif isinstance(input_, Variable):
                if input_.folded_by is not None:
                    raise ValueError(
                        f"{module.__class__.__name__} is already inside a "
                        f"{input_.folded_by.__class__.__name__}; fold a fresh module instead"
                    )
                variable_name = input_.name
                if variable_name not in variables:
                    variables[variable_name] = []
                variables[variable_name].append((name, module))
            else:
                prefix.append(name)
                explored.add(id(input_))
                self._get_inputs_and_variables_helper(input_, explored, prefix, inputs, variables)
            prefix.pop()

    def get_inputs_and_variables(self, module : Module) -> Tuple[Dict[str, Tuple[str, Module]], Dict[str, List[Tuple[str, Module]]]]:
        inputs = {}
        variables = {}
        self._get_inputs_and_variables_helper(module, set(), deque(), inputs, variables)
        if len(inputs) == 1:
            inputs = {"input" : list(inputs.values())[0]}
        return inputs, variables

    def _extract_variable(self, name : str) -> Optional[str]:
        pattern = fr"{self.VARIABLE_PREFIX}(.*)"
        matches = re.match(pattern, name)
        if matches is None:
            return None
        return matches.groups()[0]

    def _is_variable(self, name : str) -> bool:
        return self._extract_variable(name) is not None

    def build_network(self, inputs: Dict[str, Optional[Module]]) -> Module:
        for full_name, input_ in inputs.items():
            if self._is_variable(full_name):
                variable_name = self._extract_variable(full_name)
                for name, parent in self.folded_network_variables[variable_name]:
                    parent.set_input(name, input_)
            else:
                for (name, parent) in self.folded_network_inputs[full_name]:
                    parent.set_input(name, input_)
        return self.module

class SingleInputFoldedModule(FoldedModule):
    def __init__(self, module : Module):
        module = self._replace_variable(module)
        network_inputs, _ = self.get_inputs_and_variables(module)
        names = {
            name : "input"
            for name in network_inputs
        }
        super().__init__(module, names)

class ResidualBlock(FoldedModule):
    def build_network(self, inputs: Dict[str, Optional[Module]]) -> Module:
        input_module = inputs["input"]
        for (name, parent) in self.folded_network_inputs["input"]:
            parent.set_input(name, input_module)
        return self.module + input_module

class Sequential(SingleInputFoldedModule):
    def __init__(self, modules : List[Module]):
        if len(modules) == 0:
            raise ValueError("Must have at least one module!")
        for prev_module, module in zip(modules[:-1], modules[1:]):
            missing = module.missing_inputs()
            if len(missing) != 1:
                raise ValueError(
                    f"Each module after the first must have exactly one unset input, "
                    f"but {module.__class__.__name__} has {missing}"
                )
            module.set_input(missing[0], prev_module)
        super().__init__(modules[-1])
