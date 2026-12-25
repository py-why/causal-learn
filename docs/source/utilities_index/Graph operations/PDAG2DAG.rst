PDAG2DAG
============

Find a consistent DAG extension of a partially directed acyclic graph
(PDAG). The result preserves the skeleton, directed edges and unshielded
colliders of the input. More than one extension may be possible.

Usage
--------
.. code-block:: python

    from causallearn.utils.PDAG2DAG import pdag2dag
    Gd = pdag2dag(G)

Parameters
---------------
**G** is a PDAG containing directed and undirected edges.

Returns
------------------
**Gd** is a directed acyclic graph.

Raises
------
``ValueError`` if no consistent extension exists. For example, orienting
an undirected four-cycle without a chord would introduce an unshielded
collider or a directed cycle.
