import unittest
import numpy as np
from autograd.vector import KeyedVector
from autograd.modules.scalars import Variable
from autograd.modules.linear import Linear
from autograd.modules.activations import Tanh
from autograd.modules.loss import MSELoss
from autograd.modules.composition import Sequential
from autograd.optimization.optimizer import GradientDescentOptimizer


class TestGradientDescent(unittest.TestCase):
    def setUp(self):
        np.random.seed(1)
        self.x = np.random.normal(size=(20, 3))
        self.y = self.x @ np.array([[1.0], [-2.0], [0.5]]) + 0.3

    def test_single_step_matches_formula(self):
        lin = Linear(3, 1, [Variable("x")])
        loss = MSELoss(lin, Variable("y"))
        opt = GradientDescentOptimizer(loss, learning_rate=0.1)
        opt.forward({"x": self.x, "y": self.y})
        grads = loss.backward()
        expected_w = lin.parameters["weights"] - 0.1 * grads[(lin.id, "weights")]
        expected_b = lin.parameters["bias"] - 0.1 * grads[(lin.id, "bias")]
        opt.step()
        np.testing.assert_allclose(lin.parameters["weights"], expected_w)
        np.testing.assert_allclose(lin.parameters["bias"], expected_b)

    def test_updates_in_place(self):
        lin = Linear(3, 1, [Variable("x")])
        weights = lin.parameters["weights"]
        opt = GradientDescentOptimizer(MSELoss(lin, Variable("y")), learning_rate=0.1)
        opt.forward({"x": self.x, "y": self.y})
        opt.step()
        self.assertIs(lin.parameters["weights"], weights)

    def test_fits_linear_regression(self):
        lin = Linear(3, 1, [Variable("x")])
        opt = GradientDescentOptimizer(MSELoss(lin, Variable("y")), learning_rate=0.1)
        for _ in range(300):
            opt.forward({"x": self.x, "y": self.y})
            opt.step()
        np.testing.assert_allclose(lin.parameters["weights"].ravel(), [1.0, -2.0, 0.5], atol=1e-3)
        np.testing.assert_allclose(lin.parameters["bias"], [0.3], atol=1e-3)

    def test_loss_goes_down_through_sequential(self):
        net = Sequential([Linear(3, 8), Tanh(), Linear(8, 1)])
        net.set_input("x", Variable("x"))
        opt = GradientDescentOptimizer(MSELoss(net, Variable("y")), learning_rate=0.05)
        values = {"x": self.x, "y": self.y}
        start = float(opt.forward(values))
        for _ in range(50):
            opt.forward(values)
            opt.step()
        self.assertLess(float(opt.forward(values)), start / 2)

    def test_gradients_by_module(self):
        opt = GradientDescentOptimizer(Variable("x"), learning_rate=1.0)
        grads = KeyedVector({(1, "a"): 1.0, (1, "b"): 2.0, (2, "a"): 3.0})
        grouped = opt._gradients_by_module(grads)
        self.assertEqual(set(grouped), {1, 2})
        self.assertEqual(grouped[2]["a"], 3.0)
        self.assertEqual(set(grouped[1].keys()), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
