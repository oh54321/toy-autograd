import math
import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.activations import Tanh, Sigmoid, ReLU, GELU
from gradcheck import GradCheckCase


class TestActivationValues(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x")
        self.values = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])

    def test_tanh(self):
        np.testing.assert_allclose(Tanh(self.x).forward(self.values), np.tanh(self.values))
        np.testing.assert_allclose(
            Tanh(self.x, temperature=2.0).forward(self.values),
            np.tanh(self.values / 2),
        )

    def test_sigmoid(self):
        expected = 1 / (1 + np.exp(-self.values))
        np.testing.assert_allclose(Sigmoid(self.x).forward(self.values), expected)

    def test_relu(self):
        np.testing.assert_array_equal(ReLU(self.x).forward(self.values), [0, 0, 0, 0.5, 2.0])

    def test_gelu(self):
        expected = [v * 0.5 * (1 + math.erf(v / math.sqrt(2))) for v in self.values]
        np.testing.assert_allclose(GELU(self.x).forward(self.values), expected)

    def test_method_shortcuts(self):
        self.assertIsInstance(self.x.tanh(), Tanh)
        self.assertIsInstance(self.x.relu(), ReLU)

    def test_expressions(self):
        self.assertEqual(str(Tanh(self.x)), "tanh(x)")
        self.assertEqual(str(Sigmoid(self.x)), "sigmoid(x)")
        self.assertEqual(str(ReLU(self.x)), "relu(x)")
        self.assertEqual(str(GELU(self.x)), "gelu(x)")


class TestActivationGradients(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.x = Variable("x")
        self.values = {"x": np.array([[-1.5, -0.3, 0.2], [0.7, 1.1, 2.4]])}

    def test_gradients(self):
        for cls in [Tanh, Sigmoid, ReLU, GELU]:
            with self.subTest(cls.__name__):
                self.assertInputGradsMatch(cls(self.x), self.values)

    def test_sigmoid_with_temperature(self):
        self.assertInputGradsMatch(Sigmoid(self.x, temperature=3.0), self.values)

    def test_tanh_with_temperature(self):
        self.assertInputGradsMatch(Tanh(self.x, temperature=3.0), self.values)

    def test_relu_at_zero(self):
        relu = ReLU(self.x)
        relu.forward(np.array([0.0]))
        relu.backward()
        np.testing.assert_allclose(self.x.grad, [0.5])


if __name__ == "__main__":
    unittest.main()
