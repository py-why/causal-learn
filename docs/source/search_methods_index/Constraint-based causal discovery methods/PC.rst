.. _pc:

PC
==

Algorithm Introduction
--------------------------------------

Perform Peter-Clark (PC [1]_) algorithm for causal discovery. We also allowed data sets with missing values,
for which testwise-deletion PC is included (choosing ‘MV-Fisher_Z” for the test name).

If you would like to use missing-value PC [2]_, please set 'mvpc' as True.


Usage
----------------------------
.. code-block:: python

    from causallearn.search.ConstraintBased.PC import pc

    # default parameters
    cg = pc(data)

    # or customized parameters
    cg = pc(data, alpha, indep_test, stable, uc_rule, uc_priority, mvpc, correction_name, background_knowledge, verbose, show_progress)

    # visualization using pydot
    cg.draw_pydot_graph()

    # or save the graph
    from causallearn.utils.GraphUtils import GraphUtils

    pyd = GraphUtils.to_pydot(cg.G)
    pyd.write_png('simple_test.png')

    # visualization using networkx
    # cg.to_nx_graph()
    # cg.draw_nx_graph(skel=False)

Visualization using pydot is recommended. If specific label names are needed, please refer to this `usage example <https://github.com/py-why/causal-learn/blob/main/tests/TestGraphVisualization.py>`_ (e.g., 'cg.draw_pydot_graph(labels=["A", "B", "C"])' or 'GraphUtils.to_pydot(cg.G, labels=["A", "B", "C"])').

.. _Advanced Usages:

Advanced Usages
----------------------------
+ If you would like to specify parameters for the (conditional) independence test (if available), you may directly pass the parameters to the :code:`pc` call. E.g.,

  .. code-block:: python

    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import kci
    cg = pc(data, 0.05, kci, kernelZ='Polynomial', approx=False, est_width='median')

+ Reuse p-values from an earlier run by specifying a JSON cache file.
  The same test results can help compare different collider orientation rules.

  .. code-block:: python

      from causallearn.search.ConstraintBased.PC import pc

      path = "./cache/my_dataset_kci.json"
      cg1 = pc(data, indep_test="kci", cache_path=path)
      cg2 = pc(data, indep_test="kci", cache_path=path, uc_rule=1)

  The test loads an existing cache when it starts. During a run, it saves
  a checkpoint when a query arrives more than 30 seconds after the last
  save or initialization. Short runs may finish before the first save.

  **Use a separate file for each dataset, test, and test configuration.**
  Built-in statistical tests reject a cache if the data fingerprint, test
  name or recorded parameters differ. For example, KCI, FastKCI and RCIT
  each require their own cache file.

  The data fingerprint covers all values, the shape and the dtype of the
  array used by the test. It is independent of NumPy print settings and
  memory layout. Older caches relied on the displayed array, which could
  omit values. To regenerate a rejected cache, use a new file path.

+ The above advanced usages also apply to other constraint-based methods, e.g., FCI and CDNOD.


Parameters
-------------------
**data**: numpy.ndarray, shape (n_samples, n_features). Data, where n_samples is the number of samples
and n_features is the number of features.

**alpha**: desired significance level (float) in (0, 1). Default: 0.05.

**indep_test**: string, name of the independence test method. Default: 'fisherz'.
       - ":ref:`fisherz <Fisher-z test>`": Fisher's Z conditional independence test.
       - ":ref:`chisq <Chi-Square test>`": Chi-squared conditional independence test.
       - ":ref:`gsq <G-Square test>`": G-squared conditional independence test.
       - ":ref:`kci <Kernel-based conditional independence (KCI) test and independence test>`": kernel-based conditional independence test. (As a kernel method, its complexity is cubic in the sample size, so it might be slow if the same size is not small.)
       - ":ref:`mv_fisherz <Missing-value Fisher-z test>`": Missing-value Fisher's Z conditional independence test.

(For more efficient nonparametric test, you may try `FastKCI and RCIT  <https://github.com/py-why/causal-learn/pull/202>`_. Both implementations are still preliminary and there might be some issues.)


**stable**: run stabilized skeleton discovery [4]_ if True. Default: True.

**uc_rule**: how unshielded colliders are oriented. Default: 0.
       - 0: run uc_sepset.
       - 1: run maxP [3]_. Orient an unshielded triple X-Y-Z as a collider with an additional CI test.
       - 2: run definiteMaxP [3]_. Orient only the definite colliders in the skeleton and keep track of all the definite non-colliders as well.

**uc_priority** controls how PC resolves conflicting orientations of
unshielded colliders. The default is ``2``.

- ``-1`` uses the selected rule's default priority, which is ``3`` for
  ``uc_sepset`` and ``maxp``, and ``4`` for ``definite_maxp``.
- ``0`` overwrites earlier orientations.
- ``1`` makes the disputed edge bidirected.
- ``2`` keeps existing orientations and skips conflicting candidates.
- ``3`` and ``4`` rank candidates before applying the conflict check in
  ``2``. With ``uc_rule=2``, priorities ``0`` and ``1`` are unavailable.

For each candidate :math:`X \to Y \leftarrow Z`, PC tests the independence
of :math:`X` and :math:`Z` given sets :math:`S` drawn from the neighbors
of either endpoint. Conditioning on the collider :math:`Y` opens the
path through it. The two ranking heuristics use this property differently.

- Priority ``3`` takes the maximum p-value over sets containing :math:`Y`
  and processes the smallest maximum first. A small maximum means that
  all those tests gave small p-values.
- Priority ``4`` takes the maximum p-value over sets excluding :math:`Y`
  and processes the largest maximum first. A large maximum means at least
  one such set gave a large p-value.

These rankings help decide which candidate to orient first when two
candidates imply opposite directions for a shared edge. The p-values
do not measure the probability that a triple is a collider.

**mvpc**: use missing-value PC or not. Default: False.

**correction_name**. Missing value correction if using missing-value PC. Default: 'MV_Crtn_Fisher_Z'

**background_knowledge** accepts a ``BackgroundKnowledge`` instance.
Forbidding ``X -> Y`` still allows ``Y -> X``. To exclude the adjacency,
forbid both directions. Use the node names supplied to ``pc``, or
``X1``, ``X2``, and so on if you use the default names.

.. code-block:: python

    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    x, y = GraphNode("X1"), GraphNode("X2")
    bk = BackgroundKnowledge()
    bk.add_forbidden_by_node(x, y)
    bk.add_forbidden_by_node(y, x)
    cg = pc(data, background_knowledge=bk)


For detailed usage, please kindly refer to its `usage example <https://github.com/py-why/causal-learn/blob/main/tests/TestBackgroundKnowledge.py>`_.

**verbose**: True iff verbose output should be printed. Default: False.

**show_progress**: True iff the algorithm progress should be show in console. Default: True.


Returns
-------------------
**cg** : a CausalGraph object, where cg.G.graph[j,i]=1 and cg.G.graph[i,j]=-1 indicate  i --> j; cg.G.graph[i,j] = cg.G.graph[j,i] = -1 indicate i --- j; cg.G.graph[i,j] = cg.G.graph[j,i] = 1 indicates i <-> j.

.. [1] Spirtes, P., Glymour, C. N., Scheines, R., & Heckerman, D. (2000). Causation, prediction, and search. MIT press.
.. [2] Tu, R., Zhang, C., Ackermann, P., Mohan, K., Kjellström, H., & Zhang, K. (2019, April). Causal discovery in the presence of missing data. In The 22nd International Conference on Artificial Intelligence and Statistics (pp. 1762-1770). PMLR.
.. [3] Ramsey, J. (2016). Improving accuracy and scalability of the pc algorithm by maximizing p-value. arXiv preprint arXiv:1610.00378.
.. [4] Colombo, D., & Maathuis, M. H. (2014). Order-independent constraint-based causal structure learning. J. Mach. Learn. Res., 15(1), 3741-3782.