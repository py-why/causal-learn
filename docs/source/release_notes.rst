Release notes
=============

0.1.4.9
-------

Upgrading
^^^^^^^^^

Use a fresh JSON cache path for each dataset, independence test and
configuration. Older caches relied on a printed representation of the
data, which could round or omit values. The new format checks the full
array, its shape and dtype, the test name and the recorded parameters.
An incompatible cache raises ``ValueError``. See :ref:`Advanced Usages`.

Changes that can affect results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- :ref:`fci` and RLCD preserve uncertain endpoints when background knowledge
  forbids one direction. A bidirected edge can still be consistent with
  that constraint. When both directions are forbidden, the search still
  looks for a separating set before enforcing the exclusion. This can
  increase runtime. Standalone FAS records a separating set only when
  an independence test supports it.
- :ref:`pc` no longer treats an edge removed solely by background knowledge
  as evidence of an empty separating set. Moving a node between tiers now
  removes its old membership.
- DirectLiNGAM uses the same normalization for covariance and variance in
  its regression slope. This can change the causal order for small samples.
- GIN tests the selected variable columns when finding and ordering clusters.
- KCI, FastKCI and RCIT use distinct cache identifiers. The d-separation
  oracle also checks the graph before reusing a saved result.

Graph utilities and compatibility
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mec_check`` compares graphs by node name, regardless of node order.
  ``pdag2dag`` raises ``ValueError`` when no consistent extension exists.
- Reapplying an arrowhead preserves the opposite endpoint.
  ``GraphUtils.sdh`` includes the first node, counts reversals and handles
  missing edges and matching bidirected edges.
- Independence tests accept numeric object arrays from nullable pandas
  columns. Missing values still require a test that supports them.
- Granger tests work with statsmodels releases that removed ``verbose``.
