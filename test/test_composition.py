import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.linear import Linear
from autograd.modules.activations import ReLU, Tanh
from autograd.modules.loss import MSELoss
from autograd.modules.composition import (
    FoldedModule,
    SingleInputFoldedModule,
    ResidualBlock,
    Sequential,
)
from gradcheck import GradCheckCase


class TestSequential(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.first = Linear(3, 4)
        self.second = Linear(4, 2)
        self.seq = Sequential([self.first, ReLU(), self.second])
        self.batch = np.random.normal(size=(5, 3))

    def reference(self, x):
        w1, b1 = self.first.parameters["weights"], self.first.parameters["bias"]
        w2, b2 = self.second.parameters["weights"], self.second.parameters["bias"]
        return np.maximum(x @ w1 + b1, 0) @ w2 + b2

    def test_single_input(self):
        self.assertEqual(self.seq.missing_inputs(), ["x"])

    def test_empty(self):
        with self.assertRaises(ValueError):
            Sequential([])

    def test_module_with_inputs_already_set(self):
        with self.assertRaises(ValueError):
            Sequential([Linear(2, 2), Linear(2, 2, [Variable("x")])])

    def test_forward(self):
        self.seq.set_input("x", Variable("x"))
        np.testing.assert_allclose(self.seq.forward(self.batch), self.reference(self.batch))

    def test_collects_parameters(self):
        keys = set(self.seq.parameters.keys())
        expected = {
            (self.first.id, "weights"), (self.first.id, "bias"),
            (self.second.id, "weights"), (self.second.id, "bias"),
        }
        self.assertEqual(keys, expected)

    def test_parameters_share_memory(self):
        self.assertIs(self.seq.parameters[(self.first.id, "weights")], self.first.parameters["weights"])

    def test_input_grad(self):
        self.seq.set_input("x", Variable("x"))
        self.assertInputGradsMatch(self.seq, {"x": self.batch})

    def test_parameter_grads(self):
        self.seq.set_input("x", Variable("x"))
        values = {"x": self.batch}
        self.assertParameterGradsMatch(self.seq, values, self.first, key_prefix=(self.seq.id,))
        self.assertParameterGradsMatch(self.seq, values, self.second, key_prefix=(self.seq.id,))

    def test_nested(self):
        inner = Sequential([Linear(4, 4), Tanh()])
        outer = Sequential([Linear(3, 4), inner, Linear(4, 1)])
        outer.set_input("x", Variable("x"))
        self.assertInputGradsMatch(outer, {"x": self.batch})

    def test_inside_a_loss(self):
        self.seq.set_input("x", Variable("x"))
        loss = MSELoss(self.seq, Variable("y"))
        values = {"x": self.batch, "y": np.random.normal(size=(5, 2))}
        self.assertInputGradsMatch(loss, values)
        self.assertParameterGradsMatch(loss, values, self.first, key_prefix=(self.seq.id,))

    def test_saved_parameter_names(self):
        self.seq.set_input("x", Variable("x"))
        names = set(self.seq._named_parameters())
        self.assertEqual(len(names), 4)
        self.assertTrue(all(name.startswith("1.") for name in names))


class TestFold(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.batch = np.random.normal(size=(3, 2))

    def test_fold_single_hole(self):
        lin = Linear(2, 2)
        folded = lin.tanh().fold()
        self.assertIsInstance(folded, FoldedModule)
        self.assertEqual(folded.missing_inputs(), ["x"])
        folded.set_input("x", Variable("z"))
        expected = np.tanh(self.batch @ lin.parameters["weights"] + lin.parameters["bias"])
        np.testing.assert_allclose(folded.forward(self.batch), expected)

    def test_fold_keeps_free_variables_as_inputs(self):
        c = Variable("c")
        folded = (c * Linear(2, 2)).fold()
        self.assertEqual(folded.missing_inputs(), ["x"])
        self.assertIs(folded["_variable_c"], c)
        folded.set_input("x", Variable("z"))
        out = folded.forward({"z": self.batch, "c": 2.0})
        self.assertEqual(out.shape, (3, 2))

    def test_fold_grads_flow_to_outside_variables(self):
        c = Variable("c")
        folded = (c * Linear(2, 2)).fold()
        folded.set_input("x", Variable("z"))
        values = {"z": self.batch, "c": np.array([0.5, 2.0])}
        self.assertInputGradsMatch(folded, values)

    def test_two_holes_get_named(self):
        add = Linear(2, 2) + Linear(2, 2)
        folded = add.fold()
        self.assertEqual(len(folded.missing_inputs()), 2)

    def test_renaming_holes(self):
        add = Linear(2, 2) + Linear(2, 2)
        holes = add.fold().missing_inputs()
        folded = (Linear(2, 2) + Linear(2, 2)).fold(names={holes[0]: "a", holes[1]: "b"})
        self.assertEqual(sorted(folded.missing_inputs()), ["a", "b"])
        folded.set_input("a", Variable("a"))
        folded.set_input("b", Variable("b"))
        values = {"a": self.batch, "b": np.random.normal(size=(3, 2))}
        self.assertInputGradsMatch(folded, values)

    def test_single_input_shares_hole(self):
        first = Linear(2, 2)
        second = Linear(2, 2)
        folded = (first + second).fold(single_input=True)
        self.assertIsInstance(folded, SingleInputFoldedModule)
        self.assertEqual(folded.missing_inputs(), ["x"])
        folded.set_input("x", Variable("x"))
        expected = (
            self.batch @ (first.parameters["weights"] + second.parameters["weights"])
            + first.parameters["bias"] + second.parameters["bias"]
        )
        np.testing.assert_allclose(folded.forward(self.batch), expected)
        self.assertInputGradsMatch(folded, {"x": self.batch})

    def test_folding_a_variable(self):
        x = Variable("x")
        folded = x.fold()
        self.assertIs(folded["_variable_x"], x)
        np.testing.assert_allclose(folded.forward(self.batch), self.batch)

    def test_refolding_is_rejected(self):
        lin = Linear(2, 2)
        Sequential([lin, ReLU()])
        with self.assertRaises(ValueError):
            Sequential([lin, ReLU()])

    def test_folded_module_can_be_reused_as_layer(self):
        block = Linear(2, 2).relu().fold()
        net = Sequential([block, Linear(2, 1)])
        net.set_input("x", Variable("x"))
        self.assertInputGradsMatch(net, {"x": self.batch})


class TestResidualBlock(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.lin = Linear(2, 2)
        self.block = ResidualBlock(self.lin.relu())
        self.block.set_input("x", Variable("x"))
        self.batch = np.random.normal(size=(4, 2))

    def test_forward(self):
        w, b = self.lin.parameters["weights"], self.lin.parameters["bias"]
        expected = np.maximum(self.batch @ w + b, 0) + self.batch
        np.testing.assert_allclose(self.block.forward(self.batch), expected)

    def test_grads(self):
        values = {"x": self.batch}
        self.assertInputGradsMatch(self.block, values)
        self.assertParameterGradsMatch(self.block, values, self.lin, key_prefix=(self.block.id,))

    def test_zero_weights_is_identity(self):
        self.lin.set_parameters({"weights": np.zeros((2, 2)), "bias": np.zeros(2)})
        np.testing.assert_allclose(self.block.forward(self.batch), self.batch)


class TestComposedJacobians(unittest.TestCase):
    def test_d_inputs_not_supported(self):
        seq = Sequential([Linear(2, 2)])
        with self.assertRaises(NotImplementedError):
            seq.d_inputs({}, np.ones(1))
        with self.assertRaises(NotImplementedError):
            seq.d_parameters({}, np.ones(1))


if __name__ == "__main__":
    unittest.main()
