import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.aggregation import Softmax
from autograd.modules.loss import MSELoss, CrossEntropyLoss
from autograd.util import categorical_to_one_hot
from gradcheck import GradCheckCase


class TestMSELoss(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.loss = MSELoss(Variable("x"), Variable("y"))
        self.values = {"x": np.random.normal(size=(4, 3)), "y": np.random.normal(size=(4, 3))}

    def test_value(self):
        expected = np.mean((self.values["x"] - self.values["y"]) ** 2)
        self.assertAlmostEqual(float(self.loss.forward(self.values)), expected)

    def test_zero_when_equal(self):
        x = np.ones((2, 2))
        self.assertEqual(self.loss.forward({"x": x, "y": x}), 0.0)

    def test_grads(self):
        self.assertInputGradsMatch(self.loss, self.values)


class TestCrossEntropyLoss(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.loss = CrossEntropyLoss(Variable("x"), Variable("y"))
        probs = np.random.uniform(0.1, 1.0, size=(4, 3))
        self.probs = probs / probs.sum(axis=1, keepdims=True)
        self.labels = categorical_to_one_hot(np.array([0, 2, 1, 2])).astype(float)

    def test_value(self):
        expected = -np.mean(np.log(self.probs[np.arange(4), [0, 2, 1, 2]]))
        self.assertAlmostEqual(float(self.loss.forward({"x": self.probs, "y": self.labels})), expected)

    def test_perfect_prediction(self):
        values = {"x": self.labels, "y": self.labels}
        self.assertAlmostEqual(float(self.loss.forward(values)), 0.0)
        self.loss.backward()
        self.assertTrue(np.all(np.isfinite(self.loss["x"].grad)))

    def test_grads(self):
        self.assertInputGradsMatch(self.loss, {"x": self.probs, "y": self.labels})

    def test_with_softmax(self):
        logits = Variable("logits")
        loss = CrossEntropyLoss(Softmax(logits), Variable("y"))
        values = {"logits": np.random.normal(size=(4, 3)), "y": self.labels}
        loss.forward(values)
        loss.backward()
        probs = Softmax(Variable("z")).forward(values["logits"])
        np.testing.assert_allclose(logits.grad, (probs - self.labels) / 4, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
