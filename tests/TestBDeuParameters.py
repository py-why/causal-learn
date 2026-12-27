import unittest

import numpy as np

from causallearn.score.LocalScoreFunction import local_score_BDeu
from causallearn.search.PermutationBased.BOSS import boss
from causallearn.search.PermutationBased.GRaSP import grasp
from causallearn.search.ScoreBased.GES import ges


class TestBDeuParameters(unittest.TestCase):
    # X1 and X2 are weakly dependent and X3 is independent of both.
    rng = np.random.default_rng(0)
    x1 = rng.integers(0, 2, 500)
    x2 = np.where(rng.random(500) < 0.6, x1, 1 - x1)
    data = np.column_stack((x1, x2, rng.integers(0, 2, 500)))

    def test_missing_parameters_use_defaults(self):
        defaults = {"sample_prior": 1, "structure_prior": 1, "r_i_map": {0: 2, 1: 2, 2: 2}}
        for given in [{}, {"sample_prior": 10}, {"structure_prior": 0.1}, {"r_i_map": {0: 3, 1: 3, 2: 3}}]:
            with self.subTest(given):
                expected = local_score_BDeu(self.data, 0, [1], {**defaults, **given})
                self.assertEqual(local_score_BDeu(self.data, 0, [1], given), expected)

    def test_search_methods_use_parameters(self):
        searches = {
            "ges": lambda **kwargs: ges(self.data, "local_score_BDeu", **kwargs)["G"],
            "boss": lambda **kwargs: boss(self.data, "local_score_BDeu", verbose=False, **kwargs),
            "grasp": lambda **kwargs: grasp(self.data, "local_score_BDeu", verbose=False, **kwargs),
        }
        for name, search in searches.items():
            with self.subTest(name):
                self.assertEqual(search().get_num_edges(), 1)
                # A small structure prior penalizes each edge, so the weak one is dropped.
                sparse = search(parameters={"structure_prior": 1e-6})
                self.assertEqual(sparse.get_num_edges(), 0)


if __name__ == "__main__":
    unittest.main()
