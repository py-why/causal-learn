from itertools import combinations
import sys
import unittest

sys.path.append("")
import networkx as nx
import numpy as np

from causallearn.graph.Dag import Dag
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.utils.cit import d_separation
from causallearn.utils.DAG2PAG import dag2pag
from causallearn.utils.GraphUtils import GraphUtils


class TestDAG2PAG(unittest.TestCase):
    # Unit test for DAG2PAG
    def test_case1(self):
        nodes = []
        for i in range(4):
            nodes.append(GraphNode(str(i)))
        dag = Dag(nodes)
        dag.add_directed_edge(nodes[0], nodes[1])
        dag.add_directed_edge(nodes[0], nodes[2])
        dag.add_directed_edge(nodes[1], nodes[3])
        dag.add_directed_edge(nodes[2], nodes[3])
        pag = dag2pag(dag, [])
        print(pag)

    def test_case2(self):
        nodes = []
        for i in range(5):
            nodes.append(GraphNode(str(i)))
        dag = Dag(nodes)
        dag.add_directed_edge(nodes[0], nodes[1])
        dag.add_directed_edge(nodes[0], nodes[2])
        dag.add_directed_edge(nodes[1], nodes[3])
        dag.add_directed_edge(nodes[2], nodes[4])
        dag.add_directed_edge(nodes[3], nodes[4])
        pag = dag2pag(dag, [nodes[0], nodes[2]])
        print(pag)

    def test_case3(self):
        nodes = []
        X = {}
        L = {}
        for i in range(7):
            node = GraphNode(f"X{i + 1}")
            nodes.append(node)
            X[i + 1] = node
        for i in range(3):
            node = GraphNode(f"L{i + 1}")
            nodes.append(node)
            L[i + 1] = node
        dag = Dag(nodes)
        dag.add_directed_edge(L[1], X[1])
        dag.add_directed_edge(L[1], X[6])

        dag.add_directed_edge(L[2], X[1])
        dag.add_directed_edge(L[2], X[7])

        dag.add_directed_edge(L[3], X[4])
        dag.add_directed_edge(L[3], X[5])
        dag.add_directed_edge(L[3], X[7])

        dag.add_directed_edge(X[1], X[2])
        dag.add_directed_edge(X[1], X[4])

        dag.add_directed_edge(X[2], X[3])

        dag.add_directed_edge(X[3], X[5])

        dag.add_directed_edge(X[6], X[7])
        pag = dag2pag(dag, [L[1], L[2], L[3]])
        print(pag)
        graphviz_pag = GraphUtils.to_pgv(pag)
        graphviz_pag.draw("pag.png", prog='dot', format='png')

    def test_case_selection(self):
        nodes = []
        for i in range(5):
            nodes.append(GraphNode(str(i)))
        dag = Dag(nodes)
        dag.add_directed_edge(nodes[0], nodes[1])
        dag.add_directed_edge(nodes[1], nodes[2])
        dag.add_directed_edge(nodes[2], nodes[3])
        # Selection nodes
        dag.add_directed_edge(nodes[3], nodes[4])
        dag.add_directed_edge(nodes[0], nodes[4])
        pag = dag2pag(dag, islatent=[], isselection=[nodes[4]])
        print(pag)

    def test_case_orient_rules(self):
        nodes = []
        X = {}
        L = {}
        for i in range(7):
            node_name = f"X{i + 1}"
            if i + 1 == 2:
                node_name = f"L{i + 1}"
            node = GraphNode(node_name)
            nodes.append(node)
            if i + 1 == 2:
                L[2] = node
            else:
                X[i + 1] = node
        dag = Dag(nodes)
        dag.add_directed_edge(L[2], X[4])
        dag.add_directed_edge(L[2], X[5])   
        dag.add_directed_edge(L[2], X[6])

        dag.add_directed_edge(X[5], X[7])
        dag.add_directed_edge(X[1], X[4])
        dag.add_directed_edge(X[1], X[7])
        dag.add_directed_edge(X[3], X[7])   
        pag = dag2pag(dag, [L[2]])
        print(pag)
        graphviz_pag = GraphUtils.to_pgv(pag)
        graphviz_pag.draw("pag.png", prog='dot', format='png')

    def _run_dag2pag_and_fci(self, node_names, edges, latent_names):
        nodes = [GraphNode(name) for name in node_names]
        by_name = dict(zip(node_names, nodes))
        dag = Dag(nodes)
        for src, dst in edges:
            dag.add_directed_edge(by_name[src], by_name[dst])

        pag = dag2pag(dag, [by_name[name] for name in latent_names])

        obs_names = [name for name in node_names if name not in latent_names]
        ordered_names = obs_names + list(latent_names)
        idx = {name: i for i, name in enumerate(ordered_names)}
        true_dag = nx.DiGraph()
        true_dag.add_nodes_from(range(len(ordered_names)))
        for src, dst in edges:
            true_dag.add_edge(idx[src], idx[dst])

        fci_pag, _ = fci(
            np.empty((0, len(obs_names))),
            d_separation,
            0.05,
            true_dag=true_dag,
            node_names=obs_names,
            show_progress=False,
        )
        return pag, fci_pag, obs_names

    def _assert_pags_equal(self, pag, fci_pag, obs_names):
        for u, v in combinations(obs_names, 2):
            pu, pv = pag.get_node(u), pag.get_node(v)
            fu, fv = fci_pag.get_node(u), fci_pag.get_node(v)
            self.assertEqual(
                pag.is_adjacent_to(pu, pv),
                fci_pag.is_adjacent_to(fu, fv),
                msg=f"Adjacency mismatch for ({u}, {v})",
            )
            if pag.is_adjacent_to(pu, pv):
                self.assertEqual(
                    (pag.get_endpoint(pv, pu), pag.get_endpoint(pu, pv)),
                    (fci_pag.get_endpoint(fv, fu), fci_pag.get_endpoint(fu, fv)),
                    msg=f"Endpoint mismatch for ({u}, {v})",
                )

    def test_rule_r3_kite_orients_arrow_without_latents(self):
        pag, fci_pag, obs_names = self._run_dag2pag_and_fci(
            ["D", "A", "C", "B"],
            [("D", "A"), ("D", "C"), ("D", "B"), ("A", "B"), ("C", "B")],
            [],
        )
        d, b = pag.get_node("D"), pag.get_node("B")
        self.assertEqual(pag.get_endpoint(b, d), Endpoint.CIRCLE)
        self.assertEqual(pag.get_endpoint(d, b), Endpoint.ARROW)
        self._assert_pags_equal(pag, fci_pag, obs_names)

    def test_rule_r3_kite_with_leading_latent_reindexes_sepset_values(self):
        pag, fci_pag, obs_names = self._run_dag2pag_and_fci(
            ["L0", "A", "C", "B", "D"],
            [("L0", "A"), ("L0", "B"), ("D", "A"), ("D", "C"), ("D", "B"), ("C", "B")],
            ["L0"],
        )
        d, b = pag.get_node("D"), pag.get_node("B")
        self.assertEqual(pag.get_endpoint(b, d), Endpoint.CIRCLE)
        self.assertEqual(pag.get_endpoint(d, b), Endpoint.ARROW)
        self._assert_pags_equal(pag, fci_pag, obs_names)

    def test_rule_r4b_discriminating_path_sepset_lookup(self):
        pag, fci_pag, obs_names = self._run_dag2pag_and_fci(
            ["L1", "L2", "W", "U", "D", "A", "B", "C"],
            [
                ("W", "D"),
                ("W", "C"),
                ("L2", "D"),
                ("L2", "B"),
                ("L1", "A"),
                ("L1", "B"),
                ("U", "A"),
                ("D", "A"),
                ("A", "C"),
                ("B", "C"),
            ],
            ["L1", "L2"],
        )
        b, c = pag.get_node("B"), pag.get_node("C")
        self.assertEqual(pag.get_endpoint(c, b), Endpoint.TAIL)
        self.assertEqual(pag.get_endpoint(b, c), Endpoint.ARROW)
        self._assert_pags_equal(pag, fci_pag, obs_names)
