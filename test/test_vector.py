import unittest
import numpy as np
from autograd.vector import KeyedVector


class TestKeyedVector(unittest.TestCase):
    def setUp(self):
        self.a = KeyedVector({"x": 1.0, "y": np.array([1.0, 2.0])})
        self.b = KeyedVector({"y": np.array([10.0, 20.0]), "z": 3})

    def test_values_become_arrays(self):
        self.assertIsInstance(self.a["x"], np.ndarray)
        self.assertIsInstance(self.b["z"], np.ndarray)

    def test_empty(self):
        v = KeyedVector()
        self.assertEqual(len(v.keys()), 0)
        self.assertIsNone(v.get("x"))

    def test_add_takes_union_of_keys(self):
        total = self.a + self.b
        self.assertEqual(set(total.keys()), {"x", "y", "z"})
        np.testing.assert_array_equal(total["y"], [11.0, 22.0])
        self.assertEqual(total["x"], 1.0)
        self.assertEqual(total["z"], 3)

    def test_sub(self):
        diff = self.a - self.b
        np.testing.assert_array_equal(diff["y"], [-9.0, -18.0])
        self.assertEqual(diff["z"], -3)

    def test_neg(self):
        np.testing.assert_array_equal((-self.a)["y"], [-1.0, -2.0])

    def test_scalar_mul_and_div(self):
        np.testing.assert_array_equal((self.a * 2)["y"], [2.0, 4.0])
        np.testing.assert_array_equal((3 * self.a)["y"], [3.0, 6.0])
        np.testing.assert_array_equal((self.a / 2)["y"], [0.5, 1.0])

    def test_reset(self):
        self.a.reset()
        self.assertEqual(len(self.a.keys()), 0)

    def test_to_numpy_sorts_keys(self):
        v = KeyedVector({"b": 2.0, "a": 1.0, "c": 3.0})
        np.testing.assert_array_equal(v.to_numpy(), [1.0, 2.0, 3.0])

    def test_add_helper_rejects_two_nones(self):
        with self.assertRaises(ValueError):
            self.a._add(None, None)


if __name__ == "__main__":
    unittest.main()
