import unittest
import numpy as np
from autograd.modules.scalars import Variable
from autograd.modules.vision import Convolution, MaxPool
from gradcheck import GradCheckCase


def slow_conv(x, kernel):
    c_in, c_out, k, _ = kernel.shape
    pad = (k - 1) // 2
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    b, _, w, h = x.shape
    out = np.zeros((b, c_out, w, h))
    for n in range(b):
        for o in range(c_out):
            for i in range(w):
                for j in range(h):
                    out[n, o, i, j] = np.sum(padded[n, :, i:i + k, j:j + k] * kernel[:, o])
    return out


class TestConvolution(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.x = Variable("x")
        self.images = np.random.normal(size=(2, 2, 5, 4))

    def test_kernel_size_checks(self):
        with self.assertRaises(ValueError):
            Convolution(1, 1, kernel_size=2)
        with self.assertRaises(ValueError):
            Convolution(1, 1, kernel_size=-1)

    def test_needs_4d_input(self):
        with self.assertRaises(ValueError):
            Convolution(1, 1, self.x).forward(np.ones((3, 3)))

    def test_kernel_shape(self):
        conv = Convolution(2, 3, kernel_size=5)
        self.assertEqual(conv.parameters["kernel"].shape, (2, 3, 5, 5))

    def test_keeps_spatial_size(self):
        conv = Convolution(2, 3, self.x)
        self.assertEqual(conv.forward(self.images).shape, (2, 3, 5, 4))

    def test_matches_slow_version(self):
        conv = Convolution(2, 3, self.x)
        expected = slow_conv(self.images, conv.parameters["kernel"])
        np.testing.assert_allclose(conv.forward(self.images), expected)

    def test_identity_kernel(self):
        conv = Convolution(1, 1, self.x)
        kernel = np.zeros((1, 1, 3, 3))
        kernel[0, 0, 1, 1] = 1.0
        conv.set_parameters({"kernel": kernel})
        image = np.random.normal(size=(1, 1, 4, 4))
        np.testing.assert_allclose(conv.forward(image), image)

    def test_one_by_one_kernel(self):
        conv = Convolution(2, 1, self.x, kernel_size=1)
        kernel = conv.parameters["kernel"]
        expected = np.einsum("bcwh,c->bwh", self.images, kernel[:, 0, 0, 0])[:, None]
        np.testing.assert_allclose(conv.forward(self.images), expected)

    def test_input_grad(self):
        conv = Convolution(2, 3, self.x)
        self.assertInputGradsMatch(conv, {"x": self.images})

    def test_kernel_grad(self):
        conv = Convolution(2, 3, self.x)
        self.assertParameterGradsMatch(conv, {"x": self.images}, conv)

    def test_grads_with_bigger_kernel(self):
        conv = Convolution(1, 2, self.x, kernel_size=5)
        values = {"x": np.random.normal(size=(1, 1, 6, 6))}
        self.assertInputGradsMatch(conv, values)
        self.assertParameterGradsMatch(conv, values, conv)


class TestMaxPool(GradCheckCase):
    def setUp(self):
        super().setUp()
        self.x = Variable("x")

    def test_forward(self):
        image = np.array([[
            [1, 2, 0, 0],
            [3, 4, 0, 5],
            [9, 0, 1, 1],
            [0, 0, 1, 2],
        ]], dtype=float)[None]
        out = MaxPool(self.x).forward(image)
        np.testing.assert_array_equal(out, [[[[4, 5], [9, 2]]]])

    def test_odd_size_keeps_edge(self):
        image = np.arange(25.0).reshape(1, 1, 5, 5)
        out = MaxPool(self.x).forward(image)
        self.assertEqual(out.shape, (1, 1, 3, 3))
        self.assertEqual(out[0, 0, 2, 2], 24.0)
        self.assertEqual(out[0, 0, 0, 2], 9.0)

    def test_block_size(self):
        image = np.random.normal(size=(2, 3, 6, 6))
        out = MaxPool(self.x, block_size=3).forward(image)
        self.assertEqual(out.shape, (2, 3, 2, 2))
        self.assertEqual(out[1, 2, 0, 1], image[1, 2, :3, 3:].max())

    def test_needs_4d_input(self):
        with self.assertRaises(ValueError):
            MaxPool(self.x).forward(np.ones((4, 4)))

    def test_grad_goes_to_max(self):
        pool = MaxPool(self.x)
        image = np.array([[1.0, 3.0], [2.0, 0.0]]).reshape(1, 1, 2, 2)
        pool.forward(image)
        pool.backward()
        np.testing.assert_array_equal(self.x.grad, [[[[0, 1], [0, 0]]]])

    def test_grad(self):
        values = {"x": np.random.normal(size=(2, 2, 5, 4))}
        self.assertInputGradsMatch(MaxPool(self.x), values)


if __name__ == "__main__":
    unittest.main()
