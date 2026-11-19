import unittest
import numpy as np
from autograd.util import to_numpy, categorical_to_one_hot


class TestToNumpy(unittest.TestCase):
    def test_wraps_numbers(self):
        self.assertEqual(to_numpy(3).shape, ())
        self.assertEqual(to_numpy(2.5), 2.5)

    def test_leaves_arrays_alone(self):
        arr = np.arange(4)
        self.assertIs(to_numpy(arr), arr)


class TestOneHot(unittest.TestCase):
    def test_basic(self):
        labels = np.array([0, 2, 1])
        expected = np.array([
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
        ])
        np.testing.assert_array_equal(categorical_to_one_hot(labels), expected)

    def test_shifts_by_min(self):
        out = categorical_to_one_hot(np.array([3, 5]))
        np.testing.assert_array_equal(out, [[1, 0, 0], [0, 0, 1]])

    def test_keeps_leading_shape(self):
        labels = np.array([[0, 1], [1, 0]])
        out = categorical_to_one_hot(labels)
        self.assertEqual(out.shape, (2, 2, 2))
        np.testing.assert_array_equal(out[0, 1], [0, 1])


if __name__ == "__main__":
    unittest.main()
