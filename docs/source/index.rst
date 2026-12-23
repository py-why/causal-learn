.. causal-learn documentation master file, created by
   sphinx-quickstart on Tue Oct  5 17:41:19 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Causal discovery with causal-learn
==================================

Use causal-learn to estimate causal graphs from data, test conditional
independence and compare graph structures in Python. The
:doc:`getting_started` guide walks through installation and a first
example with the PC algorithm.

.. note::

   If you saved independence test results with version 0.1.4.8 or earlier,
   use a new cache file. Earlier versions could treat different datasets
   as identical. See :ref:`Advanced Usages` for details.

Source code and issue tracking are on
`GitHub <https://github.com/py-why/causal-learn>`_.

Contents
========

.. toctree::
   :maxdepth: 2

   getting_started
   release_notes

.. toctree::
   :maxdepth: 3

   search_methods_index/index

.. toctree::
   :maxdepth: 2

   independence_tests_index/index
   score_functions_index/index
   utilities_index/index


