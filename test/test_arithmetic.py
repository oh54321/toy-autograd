import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.arithmetic import (
    AdditionModule,
    SubtractionModule,
    MultiplicationModule,
    DivisionModule,
    NegationModule,
    PowerModule,
    ExponentialModule,
    LogarithmModule,
    Identity,
)
from gradcheck import GradCheckCase


class TestArithmeticForward(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")
        self.y = Variable("y")
        self.values = {"x": np.array([1.0, 2.0, 3.0]), "y": np.array([4.0, 5.0, 6.0])}

    def check(self, expr, expected):
        np.testing.assert_allclose(expr.forward(self.values), expected)

    def test_operators_build_right_modules(self):
        x, y = self.x, self.y
        self.assertIsInstance(x + y, AdditionModule)
        self.assertIsInstance(x - y, SubtractionModule)
        self.assertIsInstance(x * y, MultiplicationModule)
        self.assertIsInstance(x / y, DivisionModule)
        self.assertIsInstance(-x, NegationModule)
        self.assertIsInstance(x ** y, PowerModule)
        self.assertIsInstance(x.exp(), ExponentialModule)
        self.assertIsInstance(x.log(), LogarithmModule)

    def test_basic_ops(self):
        x, y = self.values["x"], self.values["y"]
        self.check(self.x + self.y, x + y)
        self.check(self.x - self.y, x - y)
        self.check(self.x * self.y, x * y)
        self.check(self.x / self.y, x / y)
        self.check(-self.x, -x)
        self.check(self.x ** self.y, x ** y)
        self.check(self.x.exp(), np.exp(x))
        self.check(self.y.log(), np.log(y))
        self.check(Identity(self.x), x)

    def test_reflected_ops_with_numbers(self):
        x = self.values["x"]
        self.check(2 + self.x, 2 + x)
        self.check(10 - self.x, 10 - x)
        self.check(3 * self.x, 3 * x)
        self.check(1 / self.x, 1 / x)
        self.check(2 ** self.x, 2 ** x)

    def test_reflected_ops_with_arrays(self):
        arr = np.array([1.0, -1.0, 2.0])
        self.check(arr + self.x, arr + self.values["x"])
        self.check(arr * self.x, arr * self.values["x"])

    def test_broadcasting(self):
        x = Variable("x")
        b = Variable("b")
        out = (x + b).forward({"x": np.ones((2, 3)), "b": np.array([1.0, 2.0, 3.0])})
        np.testing.assert_array_equal(out, [[2, 3, 4], [2, 3, 4]])

    def test_power_rejects_non_positive_base(self):
        with self.assertRaises(ValueError):
            (self.x ** 2).forward({"x": np.array([-1.0])})
        with self.assertRaises(ValueError):
            (self.x ** 2).forward({"x": np.array([0.0])})


class TestArithmeticGradients(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.x = Variable("x")
        self.y = Variable("y")
        self.values = {
            "x": np.random.uniform(0.5, 2.0, (2, 3)),
            "y": np.random.uniform(0.5, 2.0, (2, 3)),
        }

    def test_binary_ops(self):
        x, y = self.x, self.y
        for expr in [x + y, x - y, x * y, x / y, x ** y]:
            with self.subTest(expr=expr.expression()):
                self.assertInputGradsMatch(expr, self.values)

    def test_unary_ops(self):
        x = self.x
        for expr in [-x, x.exp(), x.log(), Identity(x)]:
            with self.subTest(expr=expr.expression()):
                self.assertInputGradsMatch(expr, {"x": self.values["x"]})

    def test_variable_used_twice(self):
        x = self.x
        expr = x * x + x / (x + 1)
        self.assertInputGradsMatch(expr, {"x": self.values["x"]})

    def test_square_by_hand(self):
        expr = self.x * self.x
        expr.forward({"x": np.array([3.0])})
        expr.backward()
        np.testing.assert_allclose(self.x.grad, [6.0])

    def test_broadcast_gradients_are_summed(self):
        b = Variable("b")
        expr = self.x * b
        values = {"x": self.values["x"], "b": np.array([1.0, 2.0, 3.0])}
        self.assertInputGradsMatch(expr, values)
        self.assertEqual(b.grad.shape, (3,))

    def test_keepdims_style_broadcast(self):
        b = Variable("b")
        expr = self.x - b
        values = {"x": self.values["x"], "b": np.array([[1.0], [2.0]])}
        self.assertInputGradsMatch(expr, values)

    def test_deeper_expression(self):
        x, y = self.x, self.y
        expr = ((x * y).exp() + 1).log() / (y ** 2) - -x
        self.assertInputGradsMatch(expr, self.values)


class TestExpressions(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")
        self.y = Variable("y")
        self.z = Variable("z")

    def test_simple(self):
        self.assertEqual(str(self.x + self.y), "x + y")
        self.assertEqual(str(self.x * 2), "x * 2")
        self.assertEqual(str(self.x.exp()), "exp(x)")
        self.assertEqual(str(self.x.log()), "log(x)")
        self.assertEqual(str(self.x ** self.y), "(x) ** (y)")

    def test_mul_wraps_sums(self):
        self.assertEqual(str((self.x + self.y) * self.z), "(x + y) * z")
        self.assertEqual(str(self.x * self.y + self.z), "x * y + z")

    def test_sub_wraps_right_side(self):
        self.assertEqual(str(self.x - (self.y - self.z)), "x - (y - z)")
        self.assertEqual(str((self.x - self.y) - self.z), "x - y - z")

    def test_div(self):
        self.assertEqual(str((self.x * self.y) / self.z), "(x * y) / z")

    def test_negation(self):
        self.assertEqual(str(-self.x), "-x")
        self.assertEqual(str(-(self.x + self.y)), "-(x + y)")
        self.assertEqual(str(self.x + -self.y), "x + (-y)")


if __name__ == "__main__":
    unittest.main()
