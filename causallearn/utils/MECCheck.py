from copy import deepcopy

import numpy as np

from causallearn.graph.Dag import Dag
from causallearn.utils.DAG2CPDAG import dag2cpdag


def mec_check(DAG1: Dag, DAG2: Dag) -> bool:
    """
    Check whether DAG1 and DAG2 are belong to the same Markov Equivalence Class

    Parameters
    ----------
    DAG1, DAG2: Direct Acyclic Graph

    Returns
    -------
    True when DAG1 and DAG2 belong to the same Markov Equivalence Class
    else False
    """

    g1 = deepcopy(DAG1)
    g2 = deepcopy(DAG2)
    cpdag_1 = dag2cpdag(g1)
    cpdag_2 = dag2cpdag(g2)

    node_map_1 = {node.get_name(): idx for node, idx in cpdag_1.node_map.items()}
    node_map_2 = {node.get_name(): idx for node, idx in cpdag_2.node_map.items()}
    if set(node_map_1.keys()) != set(node_map_2.keys()):
        return False

    order_1 = [node.get_name() for node in cpdag_1.get_nodes()]
    perm = [node_map_2[name] for name in order_1]
    return bool(np.array_equal(cpdag_1.graph, cpdag_2.graph[np.ix_(perm, perm)]))
