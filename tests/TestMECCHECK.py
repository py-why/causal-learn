import sys

sys.path.append("")
import unittest

from causallearn.graph.Dag import Dag
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.MECCheck import mec_check


class TestMECCHECK(unittest.TestCase):

    def test_case1(self):
        nodes = []
        for i in range(3):
            nodes.append(GraphNode(f"X{i + 1}"))
        dag1 = Dag(nodes)
        dag2 = Dag(nodes)

        dag1.add_directed_edge(nodes[0], nodes[1])
        dag1.add_directed_edge(nodes[0], nodes[2])
        dag1.add_directed_edge(nodes[1], nodes[2])

        dag2.add_directed_edge(nodes[0], nodes[1])
        dag2.add_directed_edge(nodes[0], nodes[2])
        dag2.add_directed_edge(nodes[2], nodes[1])
        assert mec_check(dag1, dag2)

    def test_case2(self):
        nodes = []
        for i in range(3):
            nodes.append(GraphNode(f"X{i + 1}"))
        dag1 = Dag(nodes)
        dag2 = Dag(nodes)

        dag1.add_directed_edge(nodes[0], nodes[1])
        dag1.add_directed_edge(nodes[2], nodes[1])

        dag2.add_directed_edge(nodes[1], nodes[0])
        dag2.add_directed_edge(nodes[1], nodes[2])

        assert mec_check(dag1, dag2) is False

    def test_different_node_order(self):
        n1, n2, n3 = GraphNode("X1"), GraphNode("X2"), GraphNode("X3")
        dag1 = Dag([n1, n2, n3])
        dag1.add_directed_edge(n1, n2)
        dag1.add_directed_edge(n3, n2)

        m2, m1, m3 = GraphNode("X2"), GraphNode("X1"), GraphNode("X3")
        dag2 = Dag([m2, m1, m3])
        dag2.add_directed_edge(m1, m2)
        dag2.add_directed_edge(m3, m2)

        assert mec_check(dag1, dag2) is True

    def test_different_node_names_and_sizes(self):
        n1, n2, n3 = GraphNode("X1"), GraphNode("X2"), GraphNode("X3")
        dag1 = Dag([n1, n2, n3])
        dag1.add_directed_edge(n1, n2)

        a1, a2, a3 = GraphNode("A"), GraphNode("B"), GraphNode("C")
        dag_renamed = Dag([a1, a2, a3])
        dag_renamed.add_directed_edge(a1, a2)
        assert mec_check(dag1, dag_renamed) is False

        dag_smaller = Dag([GraphNode("X1"), GraphNode("X2")])
        assert mec_check(dag1, dag_smaller) is False
