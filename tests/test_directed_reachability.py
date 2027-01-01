import pytest

from causallearn.graph.Dag import Dag
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode


@pytest.mark.parametrize('graph_type', [Dag, GeneralGraph])
@pytest.mark.parametrize('method', ['add_directed_edge', 'add_edge'])
@pytest.mark.parametrize('edges', [
    [(0, 1), (2, 3), (1, 2)],
    [(0, 2), (1, 2), (3, 4), (3, 5), (2, 3)],
    [(0, 2), (1, 2), (0, 1), (3, 4), (3, 5), (4, 5), (2, 3)],
])
def test_directed_reachability_after_insertions(graph_type, method, edges):
    nodes = [GraphNode(str(i)) for i in range(7)]
    graph = graph_type(nodes)
    adjacency = [set() for _ in nodes]
    for tail, head in edges:
        if method == 'add_edge':
            graph.add_edge(Edge(nodes[tail], nodes[head], Endpoint.TAIL, Endpoint.ARROW))
        else:
            graph.add_directed_edge(nodes[tail], nodes[head])
        adjacency[tail].add(head)
        for ancestor in range(len(nodes)):
            reached = {ancestor}
            pending = [ancestor]
            while pending:
                for child in adjacency[pending.pop()] - reached:
                    reached.add(child)
                    pending.append(child)
            for descendant in range(len(nodes)):
                assert bool(graph.dpath[descendant, ancestor]) == (descendant in reached), (
                    graph_type.__name__, method, edges, tail, head, ancestor, descendant
                )


def test_general_graph_ignores_undirected_edges_and_rebuilds_after_deletion():
    a, b, c, d = [GraphNode(name) for name in 'ABCD']
    graph = GeneralGraph([a, b, c, d])
    graph.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.TAIL))
    graph.add_directed_edge(b, c)
    graph.add_directed_edge(c, d)
    assert not graph.is_ancestor_of(a, d)
    assert graph.is_ancestor_of(b, d)
    graph.remove_edge(Edge(c, d, Endpoint.TAIL, Endpoint.ARROW))
    assert not graph.is_ancestor_of(b, d)
    assert not graph.is_ancestor_of(a, c)
    assert graph.is_ancestor_of(b, c)
    assert graph.is_ancestor_of(d, d)
