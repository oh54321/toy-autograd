import os
import tempfile
import unittest
import numpy as np
from autograd.modules.base import MissingInputError, NoValueError
from autograd.modules.scalars import Variable, Constant
from autograd.modules.arithmetic import AdditionModule
from autograd.modules.linear import Linear


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")
        self.y = Variable("y")

    def test_modules_are_topologically_ordered(self):
        a = self.x * 2
        b = a + self.y
        c = b * a
        modules = c.modules
        self.assertIs(modules[-1], c)
        for module in modules:
            for input_ in module.input_modules():
                self.assertLess(modules.index(input_), modules.index(module))

    def test_shared_module_only_listed_once(self):
        a = self.x + 1
        expr = a * a
        self.assertEqual(sum(m is a for m in expr.modules), 1)

    def test_variables_grouped_by_name(self):
        other_x = Variable("x")
        expr = self.x + other_x + self.y
        self.assertEqual(len(expr.variables["x"]), 2)
        self.assertEqual(len(expr.variables["y"]), 1)
        self.assertTrue(expr.has_variables())
        self.assertFalse(Constant(1).has_variables())

    def test_getitem_returns_input(self):
        expr = self.x + self.y
        self.assertIs(expr["left"], self.x)
        self.assertIs(expr["right"], self.y)

    def test_missing_inputs(self):
        add = AdditionModule(self.x)
        self.assertEqual(add.missing_inputs(), ["right"])
        self.assertFalse(add.has_all_inputs())
        with self.assertRaises(MissingInputError):
            add.input_items()
        self.assertEqual(add.input_modules(raise_errors=False), [self.x])

    def test_set_input(self):
        add = AdditionModule(self.x)
        add.set_input("right", self.y)
        self.assertTrue(add.has_all_inputs())
        self.assertEqual(add.forward({"x": 1.0, "y": 2.0}), 3.0)

    def test_expression_with_missing_input(self):
        add = AdditionModule()
        self.assertEqual(Linear(2, 2).expression(), "Linear(input0=None)")
        self.assertEqual(add._sub_expression(None), "None")


class TestForward(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")
        self.y = Variable("y")

    def test_forward_with_array_for_single_variable(self):
        expr = self.x * 3
        np.testing.assert_array_equal(expr.forward(np.array([1.0, 2.0])), [3.0, 6.0])

    def test_forward_with_array_needs_one_variable(self):
        with self.assertRaises(ValueError):
            (self.x + self.y).forward(np.array([1.0]))

    def test_forward_missing_variable(self):
        with self.assertRaises(ValueError):
            (self.x + self.y).forward({"x": 1.0})

    def test_forward_missing_input(self):
        with self.assertRaises(MissingInputError):
            AdditionModule(self.x).forward({"x": 1.0})

    def test_forward_sets_values_on_every_module(self):
        a = self.x + 1
        b = a * 2
        b.forward({"x": 3.0})
        self.assertEqual(a.value, 4.0)
        self.assertEqual(b.value, 8.0)

    def test_extra_variables_are_ignored(self):
        self.assertEqual((self.x + 1).forward({"x": 1.0, "unused": 5.0}), 2.0)


class TestBackward(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")

    def test_backward_before_forward(self):
        with self.assertRaises(NoValueError):
            (self.x * 2).backward()

    def test_non_scalar_needs_seed(self):
        expr = self.x * 2
        expr.forward(np.ones(3))
        with self.assertRaises(ValueError):
            expr.backward()

    def test_seed_shape_checked(self):
        expr = self.x * 2
        expr.forward(np.ones(3))
        with self.assertRaises(ValueError):
            expr.backward(np.ones(2))

    def test_seed_is_used(self):
        expr = self.x * 2
        expr.forward(np.ones(3))
        expr.backward(np.array([1.0, 0.0, -1.0]))
        np.testing.assert_array_equal(self.x.grad, [2.0, 0.0, -2.0])

    def test_fan_out_gradients_add_up(self):
        a = self.x * 3
        expr = a + a + a
        expr.forward({"x": 1.0})
        expr.backward()
        self.assertEqual(a.grad, 3.0)
        self.assertEqual(self.x.grad, 9.0)

    def test_grads_reset_between_calls(self):
        expr = self.x * self.x
        expr.forward({"x": 2.0})
        expr.backward()
        expr.backward()
        self.assertEqual(self.x.grad, 4.0)

    def test_returns_parameter_grads_keyed_by_module(self):
        lin = Linear(2, 1)
        lin.set_input("input0", self.x)
        out = lin * 1
        out.forward(np.ones((1, 2)))
        grads = out.backward()
        self.assertEqual(set(grads.keys()), {(lin.id, "weights"), (lin.id, "bias")})


class TestParameters(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")
        self.first = Linear(3, 4, [self.x])
        self.second = Linear(4, 2, [self.first])

    def test_set_parameters_in_place(self):
        weights = self.first.parameters["weights"]
        self.first.set_parameters({"weights": np.zeros((3, 4))})
        self.assertIs(self.first.parameters["weights"], weights)
        np.testing.assert_array_equal(weights, 0)

    def test_set_parameters_checks_shape(self):
        with self.assertRaises(ValueError):
            self.first.set_parameters({"weights": np.zeros((4, 3))})

    def test_named_parameters(self):
        names = set(self.second._named_parameters())
        self.assertEqual(names, {"1.weights", "1.bias", "2.weights", "2.bias"})

    def test_save_and_load(self):
        x = np.random.normal(size=(5, 3))
        before = self.second.forward(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "params.npz")
            self.second.save_parameters(path)
            for module in [self.first, self.second]:
                for value in module.parameters.to_dict().values():
                    value[...] = 0
            np.testing.assert_array_equal(self.second.forward(x), 0)
            self.second.load_parameters(path)
        np.testing.assert_allclose(self.second.forward(x), before)

    def test_load_into_different_architecture(self):
        other = Linear(3, 4, [Variable("x")], include_bias=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "params.npz")
            self.first.save_parameters(path)
            with self.assertRaises(ValueError):
                other.load_parameters(path)

    def test_load_with_wrong_shape(self):
        other = Linear(3, 5, [Variable("x")])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "params.npz")
            self.first.save_parameters(path)
            with self.assertRaises(ValueError):
                other.load_parameters(path)


if __name__ == "__main__":
    unittest.main()
