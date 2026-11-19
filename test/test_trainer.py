import io
import unittest
from contextlib import redirect_stderr
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.linear import Linear
from autograd.modules.loss import MSELoss
from autograd.optimization.optimizer import GradientDescentOptimizer
from autograd.optimization.trainer import LoopedBuffer, Trainer, IterationResult


class TestLoopedBuffer(unittest.TestCase):
    def test_wraps_around(self):
        buf = LoopedBuffer([1, 2, 3])
        self.assertEqual([next(buf) for _ in range(7)], [1, 2, 3, 1, 2, 3, 1])

    def test_len(self):
        self.assertEqual(len(LoopedBuffer("abcd")), 4)

    def test_iter_returns_self(self):
        buf = LoopedBuffer([1])
        self.assertIs(iter(buf), buf)


class TestTrainer(unittest.TestCase):
    def setUp(self):
        np.random.seed(2)
        x = np.random.normal(size=(30, 2))
        y = x @ np.array([[2.0], [-1.0]])
        self.lin = Linear(2, 1, [Variable("inputs")])
        self.loss = MSELoss(self.lin, Variable("targets"))
        self.optimizer = GradientDescentOptimizer(self.loss, learning_rate=0.1)
        self.trainer = Trainer(
            self.loss,
            self.optimizer,
            x[:20], y[:20],
            x[20:], y[20:],
            batch_size=8,
            x_name="inputs",
            y_name="targets",
        )

    def test_batches(self):
        self.assertEqual(len(self.trainer.train_batches), 3)
        batches = [self.trainer.next_batch() for _ in range(4)]
        self.assertEqual([b.index for b in batches], [0, 8, 16, 0])
        self.assertEqual(len(batches[2].x), 4)
        np.testing.assert_array_equal(batches[1].y, self.trainer.train_y[8:16])

    def test_test_loss(self):
        x, y = self.trainer.test_x, self.trainer.test_y
        w, b = self.lin.parameters["weights"], self.lin.parameters["bias"]
        expected = np.mean((x @ w + b - y) ** 2)
        self.assertAlmostEqual(self.trainer.evaluate_test_loss(), expected)

    def test_run_iteration_updates_parameters(self):
        before = self.lin.parameters["weights"].copy()
        result = self.trainer.run_iteration()
        self.assertIsInstance(result, IterationResult)
        self.assertEqual(result.batch_index, 0)
        self.assertIsNone(result.test_loss)
        self.assertFalse(np.allclose(before, self.lin.parameters["weights"]))

    def test_run(self):
        start = self.trainer.evaluate_test_loss()
        with redirect_stderr(io.StringIO()):
            self.trainer.run(5)
        results = self.trainer.iteration_results
        self.assertEqual(self.trainer.epoch, 5)
        self.assertEqual(len(results), 15)
        test_losses = [r.test_loss for r in results if r.test_loss is not None]
        self.assertEqual(len(test_losses), 5)
        self.assertLess(test_losses[-1], start)
        self.assertEqual(results[-1].epoch, 4)

    def test_run_twice_keeps_counting(self):
        with redirect_stderr(io.StringIO()):
            self.trainer.run(1)
            self.trainer.run(2)
        self.assertEqual(self.trainer.epoch, 3)
        self.assertEqual(len(self.trainer._test_losses()), 3)

    def test_format_loss(self):
        self.assertEqual(self.trainer._format_loss(None), "-")
        self.assertEqual(self.trainer._format_loss(0.123456), "0.1235")


if __name__ == "__main__":
    unittest.main()
