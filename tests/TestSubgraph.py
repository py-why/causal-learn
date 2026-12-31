import unittest

import numpy as np

from causallearn.graph.Dag import Dag
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode


class TestSubgraph(unittest.TestCase):
    def test_subgraph_preserves_node_order_and_edge_direction(self):
        for graph_type in (Dag, GeneralGraph):
            with self.subTest(graph_type=graph_type):
                a, b, c, d, e = [GraphNode(name) for name in "ABCDE"]
                graph = graph_type([a, b, c, d, e])
                for source, target in [(a, b), (a, c), (b, d), (c, e)]:
                    graph.add_directed_edge(source, target)
                original = graph.graph.copy()

                subgraph = graph.subgraph([d, b])

                self.assertEqual([node.get_name() for node in subgraph.get_nodes()], ["D", "B"])
                self.assertEqual(subgraph.get_graph_edges(), [Edge(b, d, Endpoint.TAIL, Endpoint.ARROW)])
                np.testing.assert_array_equal(graph.graph, original)
