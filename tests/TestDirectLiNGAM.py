import sys

sys.path.append("")
import unittest
from pickle import load

import numpy as np
import pandas as pd

from causallearn.search.FCMBased import lingam


class TestDirectLiNGAM(unittest.TestCase):

    def test_residual_uses_least_squares_slope(self):
        x = np.array([-2., -1., 0., 1., 2.])
        # The quadratic term is orthogonal to x, so the fitted slope is 3.
        y = 3 * x + x ** 2 - 2
        residual = lingam.DirectLiNGAM()._residual(y, x)
        np.testing.assert_allclose(residual, x ** 2 - 2, atol=1e-14)
        self.assertAlmostEqual(x @ residual, 0.)

    def test_DirectLiNGAM(self):
        np.set_printoptions(precision=3, suppress=True)
        np.random.seed(100)
        x3 = np.random.uniform(size=1000)
        x0 = 3.0 * x3 + np.random.uniform(size=1000)
        x2 = 6.0 * x3 + np.random.uniform(size=1000)
        x1 = 3.0 * x0 + 2.0 * x2 + np.random.uniform(size=1000)
        x5 = 4.0 * x0 + np.random.uniform(size=1000)
        x4 = 8.0 * x0 - 1.0 * x2 + np.random.uniform(size=1000)
        X = pd.DataFrame(np.array([x0, x1, x2, x3, x4, x5]).T, columns=['x0', 'x1', 'x2', 'x3', 'x4', 'x5'])

        model = lingam.DirectLiNGAM()
        model.fit(X)

        print(model.causal_order_)
        print(model.adjacency_matrix_)
