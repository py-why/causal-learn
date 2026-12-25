import unittest

from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.DAG2CPDAG import dag2cpdag
from causallearn.utils.PDAG2DAG import pdag2dag


class TestPDAG2DAG(unittest.TestCase):
    def test_extendable_pdag_preserves_cpdag(self):
        nodes = [GraphNode("X0"), GraphNode("X1"), GraphNode("X2")]
        g = GeneralGraph(nodes)
        g.add_edge(Edge(nodes[0], nodes[1], Endpoint.TAIL, Endpoint.TAIL))
        g.add_edge(Edge(nodes[1], nodes[2], Endpoint.TAIL, Endpoint.TAIL))

        gd = pdag2dag(g)
        assert gd.get_num_edges() == 2
        cpdag = dag2cpdag(gd)
        assert cpdag.is_undirected_from_to(nodes[0], nodes[1])
        assert cpdag.is_undirected_from_to(nodes[1], nodes[2])

    def test_non_extendable_pdag_raises_value_error(self):
        # Chordless 4-cycle has no consistent DAG extension without creating a new v-structure.
        nodes = [GraphNode(f"X{i}") for i in range(4)]
        g = GeneralGraph(nodes)
        for i in range(4):
            g.add_edge(Edge(nodes[i], nodes[(i + 1) % 4], Endpoint.TAIL, Endpoint.TAIL))

        with self.assertRaises(ValueError):
            pdag2dag(g)
