import sys

sys.path.append("")
import unittest

import math

import numpy as np

from causallearn.graph.AdjacencyConfusion import AdjacencyConfusion
from causallearn.graph.ArrowConfusion import ArrowConfusion
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.SHD import SHD
from causallearn.utils.GraphUtils import GraphUtils
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import fisherz
from causallearn.utils.DAG2CPDAG import dag2cpdag
from causallearn.utils.TXT2GeneralGraph import txt2generalgraph


class TestConfusion(unittest.TestCase):
    def test_confusion_case1(self):
        data_path = "data_linear_10.txt"
        data = np.loadtxt(data_path, skiprows=1)
        cg = pc(data, 0.05, fisherz, True, 0, 4)
        est = cg.G

        truth_dag = txt2generalgraph("TestData/graph.10.txt")
        truth_cpdag = dag2cpdag(truth_dag)

        adj = AdjacencyConfusion(truth_cpdag, est)
        arrow = ArrowConfusion(truth_cpdag, est)

        adjTp = adj.get_adj_tp()
        adjFp = adj.get_adj_fp()
        adjFn = adj.get_adj_fn()
        adjTn = adj.get_adj_tn()

        arrowsTp = arrow.get_arrows_tp()
        arrowsFp = arrow.get_arrows_fp()
        arrowsFn = arrow.get_arrows_fn()
        arrowsTn = arrow.get_arrows_tn()
        arrowsTpCE = arrow.get_arrows_tp_ce()
        arrowsFpCE = arrow.get_arrows_fp_ce()
        arrowsFnCE = arrow.get_arrows_fn_ce()
        arrowsTnCE = arrow.get_arrows_tn_ce()

        adjPrec = adj.get_adj_precision()
        adjRec = adj.get_adj_recall()
        arrowPrec = arrow.get_arrows_precision()
        arrowRec = arrow.get_arrows_recall()
        arrowPrecCE = arrow.get_arrows_precision_ce()
        arrowRecCE = arrow.get_arrows_recall_ce()

        print(f"AdjTp: {adjTp}")
        print(f"AdjFp: {adjFp}")
        print(f"AdjFn: {adjFn}")
        print(f"AdjTn: {adjTn}")

        print(f"ArrowsTp: {arrowsTp}")
        print(f"ArrowsFp: {arrowsFp}")
        print(f"ArrowsFn: {arrowsFn}")
        print(f"ArrowsTn: {arrowsTn}")
        print(f"ArrowsTpCE: {arrowsTpCE}")
        print(f"ArrowsFpCE: {arrowsFpCE}")
        print(f"ArrowsFnCE: {arrowsFnCE}")
        print(f"ArrowsTnCE: {arrowsTnCE}")

        print(f"AdjPrec: {adjPrec}")
        print(f"AdjRec: {adjRec}")
        print(f"ArrowPrec: {arrowPrec}")
        print(f"ArrowRec: {arrowRec}")
        print(f"ArrowPrecCE: {arrowPrecCE}")
        print(f"ArrowRecCE: {arrowRecCE}")

        shd = SHD(truth_cpdag, est)
        print(f"SHD: {shd.get_shd()}")

    def test_confusion_case2(self):
        data_path = "TestData/data_linear_1.txt"
        data = np.loadtxt(data_path, skiprows=1)
        cg = pc(data, 0.05, fisherz, True, 0, 4)
        est = cg.G

        truth_dag = txt2generalgraph("TestData/graph.1.txt")
        truth_cpdag = dag2cpdag(truth_dag)

        adj = AdjacencyConfusion(truth_cpdag, est)
        arrow = ArrowConfusion(truth_cpdag, est)

        adjTp = adj.get_adj_tp()
        adjFp = adj.get_adj_fp()
        adjFn = adj.get_adj_fn()
        adjTn = adj.get_adj_tn()

        arrowsTp = arrow.get_arrows_tp()
        arrowsFp = arrow.get_arrows_fp()
        arrowsFn = arrow.get_arrows_fn()
        arrowsTn = arrow.get_arrows_tn()
        arrowsTpCE = arrow.get_arrows_tp_ce()
        arrowsFpCE = arrow.get_arrows_fp_ce()
        arrowsFnCE = arrow.get_arrows_fn_ce()
        arrowsTnCE = arrow.get_arrows_tn_ce()

        adjPrec = adj.get_adj_precision()
        adjRec = adj.get_adj_recall()
        arrowPrec = arrow.get_arrows_precision()
        arrowRec = arrow.get_arrows_recall()
        arrowPrecCE = arrow.get_arrows_precision_ce()
        arrowRecCE = arrow.get_arrows_recall_ce()

        print(f"AdjTp: {adjTp}")
        print(f"AdjFp: {adjFp}")
        print(f"AdjFn: {adjFn}")
        print(f"AdjTn: {adjTn}")

        print(f"ArrowsTp: {arrowsTp}")
        print(f"ArrowsFp: {arrowsFp}")
        print(f"ArrowsFn: {arrowsFn}")
        print(f"ArrowsTn: {arrowsTn}")
        print(f"ArrowsTpCE: {arrowsTpCE}")
        print(f"ArrowsFpCE: {arrowsFpCE}")
        print(f"ArrowsFnCE: {arrowsFnCE}")
        print(f"ArrowsTnCE: {arrowsTnCE}")

        print(f"AdjPrec: {adjPrec}")
        print(f"AdjRec: {adjRec}")
        print(f"ArrowPrec: {arrowPrec}")
        print(f"ArrowRec: {arrowRec}")
        print(f"ArrowPrecCE: {arrowPrecCE}")
        print(f"ArrowRecCE: {arrowRecCE}")

        shd = SHD(truth_cpdag, est)
        print(f"SHD: {shd.get_shd()}")


def make_graph(names, directed=(), undirected=()):
    nodes = {name: GraphNode(name) for name in names}
    graph = GeneralGraph([nodes[name] for name in names])
    for a, b in directed:
        graph.add_edge(Edge(nodes[a], nodes[b], Endpoint.TAIL, Endpoint.ARROW))
    for a, b in undirected:
        graph.add_edge(Edge(nodes[a], nodes[b], Endpoint.TAIL, Endpoint.TAIL))
    return graph


class TestConfusionGroundTruth(unittest.TestCase):
    """Confusion counts on small hand-built graphs whose correct values are worked out below.

    Adjacency counts range over the n(n-1)/2 unordered node pairs. Arrow counts range over the
    n(n-1) endpoint positions: one at each end of every node pair, never a node against itself.
    """

    def assert_adjacency(self, adj, tp, fp, fn, tn):
        self.assertEqual((adj.get_adj_tp(), adj.get_adj_fp(), adj.get_adj_fn(), adj.get_adj_tn()),
                         (tp, fp, fn, tn))

    def assert_arrows(self, arrow, tp, fp, fn, tn):
        self.assertEqual((arrow.get_arrows_tp(), arrow.get_arrows_fp(),
                          arrow.get_arrows_fn(), arrow.get_arrows_tn()), (tp, fp, fn, tn))

    def assert_arrows_ce(self, arrow, tp, fp, fn, tn):
        self.assertEqual((arrow.get_arrows_tp_ce(), arrow.get_arrows_fp_ce(),
                          arrow.get_arrows_fn_ce(), arrow.get_arrows_tn_ce()), (tp, fp, fn, tn))

    def test_identical_chain(self):
        # X1 -> X2 -> X3 against itself: 3 pairs, 6 endpoint positions.
        names = ["X1", "X2", "X3"]
        truth = make_graph(names, directed=[("X1", "X2"), ("X2", "X3")])
        est = make_graph(names, directed=[("X1", "X2"), ("X2", "X3")])

        adj = AdjacencyConfusion(truth, est)
        self.assert_adjacency(adj, tp=2, fp=0, fn=0, tn=1)
        self.assertEqual(adj.get_adj_precision(), 1.0)
        self.assertEqual(adj.get_adj_recall(), 1.0)

        arrow = ArrowConfusion(truth, est)
        # Arrowheads at X2 (on X1-X2) and X3 (on X2-X3); the other 4 positions are tails or empty.
        self.assert_arrows(arrow, tp=2, fp=0, fn=0, tn=4)
        self.assert_arrows_ce(arrow, tp=2, fp=0, fn=0, tn=4)
        self.assertEqual(arrow.get_arrows_precision(), 1.0)
        self.assertEqual(arrow.get_arrows_recall(), 1.0)

        self.assertEqual(SHD(truth, est).get_shd(), 0)

    def test_reversed_and_extra_edge(self):
        # Truth: X1 -> X2 -> X3, X4 isolated. Estimate: X1 -> X2 <- X3, plus an extra X1 -> X4.
        # 6 pairs, 12 endpoint positions.
        names = ["X1", "X2", "X3", "X4"]
        truth = make_graph(names, directed=[("X1", "X2"), ("X2", "X3")])
        est = make_graph(names, directed=[("X1", "X2"), ("X3", "X2"), ("X1", "X4")])

        adj = AdjacencyConfusion(truth, est)
        # TP: X1-X2, X2-X3. FP: X1-X4. TN: X1-X3, X2-X4, X3-X4.
        self.assert_adjacency(adj, tp=2, fp=1, fn=0, tn=3)
        self.assertAlmostEqual(adj.get_adj_precision(), 2 / 3)
        self.assertEqual(adj.get_adj_recall(), 1.0)

        arrow = ArrowConfusion(truth, est)
        # TP: X2 on X1-X2. FP: X2 on X2-X3, X4 on X1-X4. FN: X3 on X2-X3. TN: the other 8.
        self.assert_arrows(arrow, tp=1, fp=2, fn=1, tn=8)
        self.assertAlmostEqual(arrow.get_arrows_precision(), 1 / 3)
        self.assertAlmostEqual(arrow.get_arrows_recall(), 1 / 2)
        # Common edges only: the arrowhead at X4 is dropped because X1-X4 is absent from the truth.
        self.assert_arrows_ce(arrow, tp=1, fp=1, fn=1, tn=9)
        self.assertAlmostEqual(arrow.get_arrows_precision_ce(), 1 / 2)
        self.assertAlmostEqual(arrow.get_arrows_recall_ce(), 1 / 2)

        # One reversed edge and one extra edge.
        self.assertEqual(SHD(truth, est).get_shd(), 2)

    def test_undirected_truth_edge(self):
        # A CPDAG edge X1 - X2 has no arrowheads; orienting it in the estimate is a false positive.
        names = ["X1", "X2"]
        truth = make_graph(names, undirected=[("X1", "X2")])
        est = make_graph(names, directed=[("X1", "X2")])

        self.assert_adjacency(AdjacencyConfusion(truth, est), tp=1, fp=0, fn=0, tn=0)
        arrow = ArrowConfusion(truth, est)
        self.assert_arrows(arrow, tp=0, fp=1, fn=0, tn=1)
        self.assertEqual(arrow.get_arrows_precision(), 0.0)
        # The truth has no arrowheads, so recall is undefined.
        self.assertTrue(math.isnan(arrow.get_arrows_recall()))
        self.assertEqual(SHD(truth, est).get_shd(), 1)

    def test_empty_graphs_count_no_self_pairs(self):
        # Two empty graphs on n nodes: every one of the n(n-1) endpoint positions is a true negative.
        for n in range(1, 6):
            names = [f"X{i + 1}" for i in range(n)]
            arrow = ArrowConfusion(make_graph(names), make_graph(names))
            self.assert_arrows(arrow, tp=0, fp=0, fn=0, tn=n * (n - 1))
            self.assert_arrows_ce(arrow, tp=0, fp=0, fn=0, tn=n * (n - 1))
            self.assert_adjacency(AdjacencyConfusion(make_graph(names), make_graph(names)),
                                  tp=0, fp=0, fn=0, tn=n * (n - 1) // 2)

    def test_empty_estimate_gives_nan_precision(self):
        names = ["X1", "X2", "X3"]
        truth = make_graph(names, directed=[("X1", "X2"), ("X2", "X3")])
        est = make_graph(names)

        adj = AdjacencyConfusion(truth, est)
        arrow = ArrowConfusion(truth, est)
        self.assertTrue(math.isnan(adj.get_adj_precision()))
        self.assertEqual(adj.get_adj_recall(), 0.0)
        self.assertTrue(math.isnan(arrow.get_arrows_precision()))
        self.assertEqual(arrow.get_arrows_recall(), 0.0)
        self.assertTrue(math.isnan(arrow.get_arrows_precision_ce()))
        self.assertTrue(math.isnan(arrow.get_arrows_recall_ce()))

        utils = GraphUtils()
        self.assertTrue(math.isnan(utils.adj_precision(truth, est)))
        self.assertEqual(utils.adj_recall(truth, est), 0.0)
        self.assertTrue(math.isnan(utils.arrow_precision(truth, est)))
        self.assertEqual(utils.arrow_recall(truth, est), 0.0)

    def test_estimate_nodes_matched_by_name(self):
        # The estimate lists its nodes in another order; counts follow names, not positions.
        truth = make_graph(["X1", "X2", "X3"], directed=[("X1", "X2")])
        est = make_graph(["X3", "X2", "X1"], directed=[("X1", "X2")])
        self.assert_adjacency(AdjacencyConfusion(truth, est), tp=1, fp=0, fn=0, tn=2)
        self.assert_arrows(ArrowConfusion(truth, est), tp=1, fp=0, fn=0, tn=5)

    def test_mismatched_node_names_raise(self):
        truth = make_graph(["X1", "X2"], directed=[("X1", "X2")])
        est = make_graph(["X1", "Y2"], directed=[("X1", "Y2")])
        with self.assertRaises(ValueError):
            AdjacencyConfusion(truth, est)
        with self.assertRaises(ValueError):
            ArrowConfusion(truth, est)
