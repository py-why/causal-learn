import unittest

import numpy as np

from causallearn.score.LocalScoreFunction import (
    local_score_cv_general,
    local_score_cv_multi,
)
from causallearn.search.ScoreBased.GES import ges


class TestGeneralizedScore(unittest.TestCase):
    # Same data as tests/TestLocalScore.py: X, an independent X', Y = X + noise, Z = Y + noise.
    np.random.seed(10)
    X = np.random.randn(300, 1)
    X_prime = np.random.randn(300, 1)
    Y = X + 0.5 * np.random.randn(300, 1)
    Z = Y + 0.5 * np.random.randn(300, 1)
    data = np.hstack((X, X_prime, Y, Z))

    # Scores of node 0 from causal-learn 0.1.3.8 (numpy 1.26), where the kernels were np.mat
    # and centered as H * K * H with matrix products, as in the original MATLAB code. Signs are
    # flipped to the current higher-is-better convention.
    expected_cv_general = {(): -927.0125531373594, (1,): -927.6576388219179, (2,): -901.1400155962681}
    expected_cv_multi = {(): -895.4801768842757, (1,): -895.8552043134383, (2,): -873.5510992093754}

    def test_cv_general_matches_np_mat_version(self):
        parameters = {"kfold": 10, "lambda": 0.01}
        for parents, expected in self.expected_cv_general.items():
            score = local_score_cv_general(self.data, 0, list(parents), parameters)
            np.testing.assert_allclose(score, expected, rtol=1e-6)

    def test_cv_multi_matches_np_mat_version(self):
        parameters = {"kfold": 10, "lambda": 0.01, "dlabel": {i: [i] for i in range(4)}}
        for parents, expected in self.expected_cv_multi.items():
            score = local_score_cv_multi(self.data, 0, list(parents), parameters)
            np.testing.assert_allclose(score, expected, rtol=1e-6)

    def test_ges_cv_general_independent_data_has_no_edges(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((200, 3))
        G = ges(data, score_func="local_score_CV_general")["G"]
        self.assertEqual(G.get_graph_edges(), [])


if __name__ == "__main__":
    unittest.main()
