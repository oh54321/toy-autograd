import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.linear import Linear
from gradcheck import GradCheckCase


class TestLinear(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.x = Variable("x")
        self.batch = np.random.normal(size=(4, 3))

    def test_default_has_one_empty_input(self):
        lin = Linear(3, 2)
        self.assertEqual(lin.inputs, {"input0": None})
        self.assertEqual(lin.parameters["weights"].shape, (3, 2))
        self.assertEqual(lin.parameters["bias"].shape, (2,))

    def test_n_inputs(self):
        lin = Linear(3, 2, n_inputs=3)
        self.assertEqual(lin.missing_inputs(), ["input0", "input1", "input2"])

    def test_forward(self):
        lin = Linear(3, 2, [self.x])
        expected = self.batch @ lin.parameters["weights"] + lin.parameters["bias"]
        np.testing.assert_allclose(lin.forward(self.batch), expected)

    def test_without_bias(self):
        lin = Linear(3, 2, [self.x], include_bias=False)
        self.assertNotIn("bias", lin.parameters.keys())
        np.testing.assert_array_equal(lin.bias, np.zeros(2))
        np.testing.assert_allclose(lin.forward(self.batch), self.batch @ lin.parameters["weights"])

    def test_multiple_inputs_are_summed(self):
        y = Variable("y")
        lin = Linear(3, 2, [self.x, y])
        other = np.random.normal(size=(4, 3))
        expected = (self.batch + other) @ lin.parameters["weights"] + lin.parameters["bias"]
        np.testing.assert_allclose(lin.forward({"x": self.batch, "y": other}), expected)

    def test_extra_batch_dims(self):
        lin = Linear(3, 2, [self.x])
        x = np.random.normal(size=(2, 5, 3))
        self.assertEqual(lin.forward(x).shape, (2, 5, 2))

    def test_input_grads(self):
        lin = Linear(3, 2, [self.x])
        self.assertInputGradsMatch(lin, {"x": self.batch})

    def test_parameter_grads(self):
        lin = Linear(3, 2, [self.x])
        self.assertParameterGradsMatch(lin, {"x": self.batch}, lin)

    def test_parameter_grads_no_bias(self):
        lin = Linear(3, 2, [self.x], include_bias=False)
        self.assertParameterGradsMatch(lin, {"x": self.batch}, lin)

    def test_grads_with_two_inputs(self):
        y = Variable("y")
        lin = Linear(3, 2, [self.x, y])
        values = {"x": self.batch, "y": np.random.normal(size=(4, 3))}
        self.assertInputGradsMatch(lin, values)
        self.assertParameterGradsMatch(lin, values, lin)

    def test_grads_with_extra_batch_dims(self):
        lin = Linear(3, 2, [self.x])
        values = {"x": np.random.normal(size=(2, 2, 3))}
        self.assertInputGradsMatch(lin, values)
        self.assertParameterGradsMatch(lin, values, lin)

    def test_stacked_layers(self):
        first = Linear(3, 4, [self.x])
        second = Linear(4, 2, [first.tanh()])
        values = {"x": self.batch}
        self.assertInputGradsMatch(second, values)
        self.assertParameterGradsMatch(second, values, first)
        self.assertParameterGradsMatch(second, values, second)


if __name__ == "__main__":
    unittest.main()
