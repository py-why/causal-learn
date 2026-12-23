.. _fci:

FCI
=====

Algorithm Introduction
--------------------------------------

Causal Discovery with Fast Causal Inference (FCI [1]_).


Usage
----------------------------
.. code-block:: python

    from causallearn.search.ConstraintBased.FCI import fci

    # default parameters
    g, edges = fci(data)

    # FastKCI and RCIT are experimental. Select either test by name.
    g, edges = fci(data, independence_test_method="fastkci", K=5, J=8)
    g, edges = fci(data, independence_test_method="rcit", num_f=100)

    # visualization
    from causallearn.utils.GraphUtils import GraphUtils

    pdy = GraphUtils.to_pydot(g)
    pdy.write_png('simple_test.png')

Visualization using pydot is recommended. If specific label names are needed, please refer to this `usage example <https://github.com/py-why/causal-learn/blob/main/tests/TestGraphVisualization.py>`_.


Parameters
-------------------
**dataset**: numpy.ndarray, shape (n_samples, n_features). Data, where n_samples is the number of samples
and n_features is the number of features.

**independence_test_method** accepts a built-in or :ref:`registered <custom_ci_tests>` test name. The default is ``'fisherz'``.
       - ":ref:`fisherz <Fisher-z test>`": Fisher's Z conditional independence test.
       - ":ref:`chisq <Chi-Square test>`": Chi-squared conditional independence test.
       - ":ref:`gsq <G-Square test>`": G-squared conditional independence test.
       - ":ref:`kci <Kernel-based conditional independence (KCI) test and independence test>`": kernel-based conditional independence test. (As a kernel method, its complexity is cubic in the sample size, so it might be slow if the same size is not small.)
       - ":ref:`mv_fisherz <Missing-value Fisher-z test>`": Missing-value Fisher's Z conditional independence test.

(For more efficient nonparametric test, you may try `FastKCI and RCIT  <https://github.com/py-why/causal-learn/pull/202>`_. Both implementations are still preliminary and there might be some issues.)


**alpha**: Significance level of individual partial correlation tests. Default: 0.05.

**depth**: The depth for the fast adjacency search, or -1 if unlimited. Default: -1.

**max_path_length**: the maximum length of any discriminating path, or -1 if unlimited. Default: -1.

**verbose**: True is verbose output should be printed or logged. Default: False.

**background_knowledge** accepts a ``BackgroundKnowledge`` instance.
For an adjacent pair, forbidding ``Y -> X`` places an arrowhead at Y.
By itself, this constraint leaves the mark at X open, so ``X o-> Y``
can still become ``X <-> Y``. Requiring ``X -> Y`` on that adjacency
specifies both endpoints.

Forbidding both directions excludes the adjacency. FCI still tests the
pair to find a separating set. For example, if two children of a common
cause cannot be adjacent, they may still be marginally dependent.
FCI applies any remaining exclusions after the orientation rules run.
This can increase the number of independence tests when many pairs are
excluded. The usual search depth limits still apply.


For detailed usage, please kindly refer to its `usage example <https://github.com/py-why/causal-learn/blob/main/tests/TestBackgroundKnowledge.py>`_.

**cache_path** optionally specifies a JSON file for reusing independence test results. See :ref:`Advanced Usages`.

**show_progress**: True iff the algorithm progress should be show in console. Default: True.

Returns
-------------------
**g**: a GeneralGraph object, where g.graph is a PAG and the illustration of its end nodes is as follows (denotes G = g.graph):

.. image:: pag.png
  :width: 500


**edges** contains all edges of the returned PAG. FCI annotates fully
directed edges with two properties. The first describes directness
(``dd`` for definitely direct or ``pd`` for possibly direct). The second
describes latent confounding (``nl`` for a visible edge or ``pl`` for one
that may be confounded). Edges with circles do not carry these labels.

During this step FCI prints only the visible directed edges. To inspect
every edge, including those omitted from this output, use the returned list.

.. code-block:: python

    for edge in edges:
        print(edge, [prop.name for prop in edge.properties])


.. [1] Spirtes, P., Meek, C., & Richardson, T. (1995, August). Causal inference in the presence of latent variables and selection bias. In Proceedings of the Eleventh conference on Uncertainty in artificial intelligence (pp. 499-506).
