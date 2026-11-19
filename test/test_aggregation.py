import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.aggregation import Softmax
from gradcheck import GradCheckCase


class TestSoftmax(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.x = Variable("x")
        self.logits = np.random.normal(size=(4, 5))

    def test_rows_sum_to_one(self):
        out = Softmax(self.x).forward(self.logits)
        np.testing.assert_allclose(out.sum(axis=1), np.ones(4))
        self.assertTrue(np.all(out > 0))

    def test_matches_formula(self):
        expected = np.exp(self.logits) / np.exp(self.logits).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(Softmax(self.x).forward(self.logits), expected)

    def test_large_logits_dont_overflow(self):
        out = Softmax(self.x).forward(np.array([[1000.0, 1000.0]]))
        np.testing.assert_allclose(out, [[0.5, 0.5]])

    def test_shift_invariant(self):
        softmax = Softmax(self.x)
        a = softmax.forward(self.logits)
        b = softmax.forward(self.logits + 3.0)
        np.testing.assert_allclose(a, b)

    def test_only_2d(self):
        with self.assertRaises(ValueError):
            Softmax(self.x).forward(np.ones(3))
        with self.assertRaises(ValueError):
            Softmax(self.x).forward(np.ones((2, 2, 2)))

    def test_grad(self):
        self.assertInputGradsMatch(Softmax(self.x), {"x": self.logits})

    def test_grad_after_linear_ops(self):
        expr = Softmax(self.x * 2 + 1)
        self.assertInputGradsMatch(expr, {"x": self.logits})


if __name__ == "__main__":
    unittest.main()
