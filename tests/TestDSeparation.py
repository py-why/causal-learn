import itertools
import unittest

import networkx as nx
import numpy as np

from causallearn.graph.Dag import Dag
from causallearn.graph.GraphNode import GraphNode


class TestDSeparation(unittest.TestCase):

    def test_unreachable_node_with_cycle_in_skeleton(self):
        # The search used to loop for ever here: conditioning on the collider X3 opens
        # the triangle, and there is no path to X4.
        nodes = [GraphNode(f"X{i + 1}") for i in range(4)]
        dag = Dag(nodes)
        dag.add_directed_edge(nodes[0], nodes[1])
        dag.add_directed_edge(nodes[0], nodes[2])
        dag.add_directed_edge(nodes[1], nodes[2])

        self.assertTrue(dag.is_dseparated_from(nodes[0], nodes[3], [nodes[2]]))

    def test_random_dags_against_networkx(self):
        d_separated = getattr(nx, "is_d_separator", None) or nx.d_separated
        rng = np.random.default_rng(0)
        for _ in range(50):
            n = int(rng.integers(3, 6))
            edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.5]
            nodes = [GraphNode(f"X{i + 1}") for i in range(n)]
            dag = Dag(nodes)
            for i, j in edges:
                dag.add_directed_edge(nodes[i], nodes[j])
            graph = nx.DiGraph(edges)
            graph.add_nodes_from(range(n))

            for x, y in itertools.combinations(range(n), 2):
                others = [k for k in range(n) if k not in (x, y)]
                for size in range(len(others) + 1):
                    for z in itertools.combinations(others, size):
                        self.assertEqual(
                            dag.is_dseparated_from(nodes[x], nodes[y], [nodes[k] for k in z]),
                            d_separated(graph, {x}, {y}, set(z)),
                            (edges, x, y, z),
                        )


if __name__ == "__main__":
    unittest.main()
