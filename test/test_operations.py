import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.operations import Index, Stack, Concat, Reshape, Flatten
from gradcheck import GradCheckCase


class TestIndex(GradCheckCase):
    def test_forward(self):
        x = np.arange(12.0).reshape(3, 4)
        np.testing.assert_array_equal(Index(2, Variable("x")).forward(x), x[:, 2])

    def test_grad(self):
        self.assertInputGradsMatch(Index(1, Variable("x")), {"x": np.random.normal(size=(3, 4))})

    def test_grad_only_hits_column(self):
        x = Variable("x")
        idx = Index(0, x)
        idx.forward(np.ones((2, 3)))
        idx.backward(np.array([5.0, 7.0]))
        np.testing.assert_array_equal(x.grad, [[5, 0, 0], [7, 0, 0]])


class TestStack(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.a = Variable("a")
        self.b = Variable("b")
        self.values = {"a": np.random.normal(size=(3, 2)), "b": np.random.normal(size=(3, 2))}

    def test_needs_modules_or_count(self):
        with self.assertRaises(ValueError):
            Stack()
        self.assertEqual(Stack(n_inputs=2).missing_inputs(), ["input0", "input1"])

    def test_forward(self):
        out = Stack([self.a, self.b]).forward(self.values)
        self.assertEqual(out.shape, (3, 2, 2))
        np.testing.assert_array_equal(out[:, 1], self.values["b"])

    def test_grad(self):
        self.assertInputGradsMatch(Stack([self.a, self.b]), self.values)

    def test_stack_of_indices_is_identity(self):
        x = Variable("x")
        stacked = Stack([Index(i, x) for i in range(3)])
        arr = np.random.normal(size=(2, 3))
        np.testing.assert_array_equal(stacked.forward(arr), arr)
        self.assertInputGradsMatch(stacked, {"x": arr})


class TestConcat(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.a = Variable("a")
        self.b = Variable("b")
        self.values = {"a": np.random.normal(size=(2, 3)), "b": np.random.normal(size=(2, 1))}

    def test_needs_modules_or_count(self):
        with self.assertRaises(ValueError):
            Concat()

    def test_forward(self):
        out = Concat([self.a, self.b]).forward(self.values)
        np.testing.assert_array_equal(out, np.concatenate([self.values["a"], self.values["b"]], axis=1))

    def test_grad(self):
        self.assertInputGradsMatch(Concat([self.a, self.b]), self.values)

    def test_grad_with_images(self):
        values = {"a": np.random.normal(size=(2, 1, 3, 3)), "b": np.random.normal(size=(2, 2, 3, 3))}
        self.assertInputGradsMatch(Concat([self.a, self.b]), values)


class TestReshape(GradCheckCase):
    def test_keeps_batch_dim(self):
        x = np.arange(24.0).reshape(2, 12)
        out = Reshape((3, 4), Variable("x")).forward(x)
        np.testing.assert_array_equal(out, x.reshape(2, 3, 4))

    def test_flatten(self):
        x = np.random.normal(size=(2, 3, 4, 5))
        out = Flatten(Variable("x")).forward(x)
        self.assertEqual(out.shape, (2, 60))

    def test_grads(self):
        values = {"x": np.random.normal(size=(2, 2, 3))}
        self.assertInputGradsMatch(Reshape((3, 2), Variable("x")), values)
        self.assertInputGradsMatch(Flatten(Variable("x")), values)


if __name__ == "__main__":
    unittest.main()
