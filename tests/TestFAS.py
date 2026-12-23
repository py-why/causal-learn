import os
import random
import unittest

import numpy as np
from networkx import DiGraph

from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.cit import CIT, chisq, fisherz, kci, d_separation
from causallearn.utils.FAS import fas
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge


class TestFAS(unittest.TestCase):
    def test_forbidden_pair_needs_independence_to_record_a_separating_set(self):
        data = np.zeros((10, 3))
        nodes = [GraphNode(f"X{i + 1}") for i in range(3)]
        bk = BackgroundKnowledge().add_forbidden_by_node(nodes[1], nodes[2])
        bk.add_forbidden_by_node(nodes[2], nodes[1])
        fork = DiGraph([(0, 1), (0, 2)])
        collider = DiGraph([(1, 0), (2, 0)])
        for stable in (True, False):
            for dag in (fork, collider):
                with self.subTest(stable=stable, edges=list(dag.edges)):
                    test = CIT(data, d_separation, true_dag=dag)
                    graph, sep_sets, _ = fas(data, nodes, test, knowledge=bk,
                                             stable=stable, show_progress=False)
                    self.assertFalse(graph.is_adjacent_to(nodes[1], nodes[2]))
                    for pair in ((1, 2), (2, 1)):
                        if dag is fork:
                            self.assertNotIn(pair, sep_sets)
                        else:
                            self.assertEqual(sep_sets[pair], set())

    def test_inputs(self):
        data = np.loadtxt('tests/data_linear_10.txt', skiprows=1)
        alpha = 0.05
        cit = CIT(data, fisherz, alpha=alpha)
        nodes = [GraphNode(f"X{i + 1}") for i in range(data.shape[1])]
        bgk = BackgroundKnowledge()
        self.assertRaises(TypeError, fas, data=None, nodes=nodes, independence_test_method=cit, alpha=alpha, knowledge=bgk, verbose=False)
        self.assertRaises(TypeError, fas, data=data, nodes=None, independence_test_method=cit, alpha=alpha, knowledge=bgk, verbose=False)
        self.assertRaises(TypeError, fas, data=data, nodes=nodes, independence_test_method=None, alpha=alpha, knowledge=bgk, verbose=False)
        self.assertRaises(TypeError, fas, data=data, nodes=nodes, independence_test_method=cit, alpha=1, knowledge=bgk, verbose=False)
        self.assertRaises(TypeError, fas, data=data, nodes=nodes, independence_test_method=cit, alpha=0, knowledge=bgk, verbose=False)
        self.assertRaises(TypeError, fas, data=data, nodes=nodes, independence_test_method=cit, alpha=alpha, knowledge=data, verbose=False)

    @staticmethod
    def run_test_with_random_background(data, cit, alpha):
        random.seed(42)

        nodes = [GraphNode(f"X{i + 1}") for i in range(data.shape[1])]
        bgk = BackgroundKnowledge()
        for _ in range(5):
            node1, node2 = random.sample(nodes, 2)
            bgk.add_forbidden_by_node(node1, node2)
            bgk.add_forbidden_by_node(node2, node1)
            G, edges, test_results = fas(data, nodes, cit, alpha, knowledge=bgk, verbose=False)
            assert G.num_vars == data.shape[1], 'Graph should contain the same number of nodes as variables.'
            assert all(G.get_edge(x, y) is None for x, y in bgk.forbidden_rules_specs), 'Graph contains forbidden edges.'

    @staticmethod
    def run_test_at_depths(data, cit, alpha):
        random.seed(42)

        nodes = [GraphNode(f"X{i + 1}") for i in range(data.shape[1])]
        for _ in range(3):
            depth = random.randint(1, min(data.shape[1], 5))
            G, edges, test_results = fas(data, nodes, cit, alpha, depth=depth, verbose=False)
            assert max(len(S) for _, _, S in test_results.keys()) <= depth, 'Tests performed with depth greater than maximum depth.'

    def test_bnlearn_discrete_datasets(self):
        benchmark_names = [
            "asia", "cancer", "earthquake", "sachs", "survey",
            "alarm", "barley", "child", "insurance", "water",
            "hailfinder", "hepar2", "win95pts",
            "andes"
        ]

        bnlearn_path = 'tests/TestData/bnlearn_discrete_10000/data'
        alpha = 0.05
        for bname in benchmark_names:
            print(f'Testing discrete dataset "{bname}...')
            data = np.loadtxt(os.path.join(bnlearn_path, f'{bname}.txt'), skiprows=1)
            cit = CIT(data, chisq, alpha=alpha)
            TestFAS.run_test_with_random_background(data, cit, alpha)
            TestFAS.run_test_at_depths(data, cit, alpha)

    def test_continuous_dataset(self):
        print('Testing continuous dataset...')
        data = np.loadtxt('tests/data_linear_10.txt', skiprows=1)
        alpha = 0.05
        cit = CIT(data, fisherz, alpha=alpha)
        TestFAS.run_test_with_random_background(data, cit, alpha)
        TestFAS.run_test_at_depths(data, cit, alpha)
