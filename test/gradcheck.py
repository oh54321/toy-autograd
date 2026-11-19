import unittest
import numpy as np


def numerical_grad(f, x, eps=1e-6):
    grad = np.zeros(x.shape)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + eps
        up = f()
        x[idx] = old - eps
        down = f()
        x[idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


class GradCheckCase(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def _weighted_output(self, out, values, seed):
        return float(np.sum(out.forward(values) * seed))

    def _seed_for(self, out, values):
        shape = np.shape(out.forward(values))
        return np.random.normal(size=shape)

    def assertInputGradsMatch(self, out, values, atol=1e-5):
        values = {name: np.array(v, dtype=float) for name, v in values.items()}
        seed = self._seed_for(out, values)
        out.forward(values)
        out.backward(seed)
        analytic = {
            name: sum(var.grad for var in variables)
            for name, variables in out.variables.items()
        }
        for name, x in values.items():
            expected = numerical_grad(lambda: self._weighted_output(out, values, seed), x)
            np.testing.assert_allclose(analytic[name], expected, atol=atol, err_msg=name)

    def assertParameterGradsMatch(self, out, values, module, key_prefix=(), atol=1e-5):
        values = {name: np.array(v, dtype=float) for name, v in values.items()}
        seed = self._seed_for(out, values)
        out.forward(values)
        grads = out.backward(seed)
        for name, param in module.parameters.items():
            key = (module.id, name)
            for outer_id in reversed(key_prefix):
                key = (outer_id, key)
            expected = numerical_grad(lambda: self._weighted_output(out, values, seed), param)
            np.testing.assert_allclose(grads[key], expected, atol=atol, err_msg=str(name))
