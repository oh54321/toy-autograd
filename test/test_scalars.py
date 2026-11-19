import unittest
import numpy as np
from autograd.modules.base import UnassignedError
from autograd.modules.scalars import Constant, Variable


class TestConstant(unittest.TestCase):
    def test_value(self):
        c = Constant(2)
        self.assertEqual(c.forward({}), 2)
        np.testing.assert_array_equal(Constant(np.ones(3)).forward({}), np.ones(3))

    def test_expression(self):
        self.assertEqual(Constant(1.5).expression(), "1.5")
        self.assertEqual(Constant(-2).expression(), "(-2)")
        self.assertEqual(Constant(1 / 3).expression(), "0.3333")

    def test_no_gradients(self):
        c = Constant(5.0)
        self.assertEqual(len(c.d_inputs({}, np.ones(())).keys()), 0)
        self.assertEqual(len(c.d_parameters({}, np.ones(())).keys()), 0)


class TestVariable(unittest.TestCase):
    def test_forward(self):
        x = Variable("x")
        self.assertEqual(x.forward({"x": 4.0}), 4.0)

    def test_unassigned(self):
        with self.assertRaises(UnassignedError):
            Variable("x").evaluate({})

    def test_equality_is_by_name(self):
        self.assertEqual(Variable("x"), Variable("x"))
        self.assertNotEqual(Variable("x"), Variable("y"))
        self.assertNotEqual(Variable("x"), "x")

    def test_expression(self):
        self.assertEqual(Variable("foo").expression(), "foo")

    def test_variables_lookup(self):
        x = Variable("x")
        self.assertEqual(list(x.variables), ["x"])
        self.assertIs(x.variables["x"][0], x)


if __name__ == "__main__":
    unittest.main()
