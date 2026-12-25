===============
Getting started
===============



News
^^^^^^^^^^^^

Causal discovery is now available **anytime**, **anywhere**!

Check out our latest online agentic version of causal-learn: `causallearn.com <https://causallearn.com/>`_.

Installation
^^^^^^^^^^^^

Install via PyPI
----------------

Install the latest release from `PyPI <https://pypi.org/project/causal-learn/>`_
in your Python environment.

.. code-block:: console

   $ python -m pip install --upgrade causal-learn

Pip installs the required Python dependencies. To render graphs using
pydot, also install `Graphviz <https://graphviz.org/download/>`_ and
make sure the ``dot`` executable is on your PATH.

Install from source
-------------------

.. code-block:: console

   $ git clone https://github.com/py-why/causal-learn.git
   $ cd causal-learn
   $ python -m pip install -e .

Running examples
^^^^^^^^^^^^^^^^

This example estimates a graph from three continuous variables. Rows
are observations and columns are variables.

.. code-block:: python

   import numpy as np
   from causallearn.search.ConstraintBased.PC import pc

   rng = np.random.default_rng(7)
   x, y, noise = rng.normal(size=(3, 1000))
   data = np.column_stack((x, y, x + y + noise))
   result = pc(data, node_names=["X", "Y", "Z"], show_progress=False)
   print(result.G)

See :ref:`pc` for orientation options, :ref:`fci` for settings with
latent confounders and :ref:`custom_ci_tests` to register a test.
The `tests directory <https://github.com/py-why/causal-learn/tree/main/tests>`_
contains more examples.

Benchmarks
^^^^^^^^^^^^
For the convenience of our community, `CMU-CLeaR <https://www.cmu.edu/dietrich/causality>`_ group maintains a list of benchmark datasets including real-world scenarios and various learning tasks. Please refer to the following links:

- `https://github.com/cmu-phil/example-causal-datasets <https://github.com/cmu-phil/example-causal-datasets>`_ (maintained by Joseph Ramsey)
- `https://www.cmu.edu/dietrich/causality/projects/causal_learn_benchmarks <https://www.cmu.edu/dietrich/causality/projects/causal_learn_benchmarks>`_

Please feel free to let us know if you have any recommendation regarding causal datasets with high-quality. We are grateful for any effort that benefits the development of causality community.

Contributors
^^^^^^^^^^^^

**Advisors**: Kun Zhang, Joseph Ramsey, Mingming Gong, Ruichu Cai, Shohei Shimizu, Peter Spirtes, Clark Glymour

**Coordinators**: Yujia Zheng, Biwei Huang, Wei Chen

**Online platform**: Vishal Verma, Mantej Gill, Guangyi Chen, Haoyue Dai, Yujia Zheng

**Developers**:

- All `community contributors <https://github.com/py-why/causal-learn/graphs/contributors>`_
- Wei Chen, Biwei Huang, Yuequn Liu, Zhiyi Huang, Feng Xie, Haoyue Dai, Xiaokai Huang, Yiwen Qiu: :ref:`PC <pc>`, :ref:`FCI <fci>`, :ref:`GES <ges>`, :ref:`GIN <gin>`, and :ref:`graph operations <graphoperation>`.
- Mingming Gong, Erdun Gao, Aoqi Zuo, Oliver Schacht: :ref:`PNL <pnl>`, :ref:`ANM <anm>`, :ref:`Granger causality <granger>`, :ref:`KCI <Kernel-based conditional independence (KCI) test and independence test>`, and some other tests (e.g., RCIT, FastKCI).
- Shohei Shimizu, Takashi Nicholas Maeda, Takashi Ikeuchi: :ref:`LiNGAM-based methods <lingam>`.
- Madelyn Glymour: several helpers.
- Ruibo Tu: :ref:`Missing-value/test-wise deletion PC <pc>`.
- Wai-Yin Lam: :ref:`PC <pc>`.
- Biwei Huang: :ref:`CD-NOD <cdnod>`.
- Ignavier Ng, Yujia Zheng: :ref:`Exact search <exactsearch>`.
- Bryan Andrews, Joseph Ramsey: :ref:`GRaSP <GRaSP>`, :ref:`BOSS <BOSS>`.
- Joseph Ramsey, Wei Chen, Zhiyi Huang: :ref:`Evaluations <evaluation>`.
- Longkang Li, Haoyue Dai: :ref:`DGES <dges>`.
- Xinshuai Dong, Yujia Zheng: :ref:`RLCD <rlcd>`.
- Vishal Verma, Mantej Gill, Yujia Zheng, Haoyue Dai: `agentic version <https://causallearn.com>`_

**Quality control**: Yewen Fan, Zhiyi Huang, Haoyue Dai, Yujia Zheng, Ignavier Ng, Xiangchen Song


Citation
^^^^^^^^^^^^


Please cite as:

.. code-block:: none

  @article{zheng2024causal,
    title={Causal-learn: Causal discovery in python},
    author={Zheng, Yujia and Huang, Biwei and Chen, Wei and Ramsey, Joseph and Gong, Mingming and Cai, Ruichu and Shimizu, Shohei and Spirtes, Peter and Zhang, Kun},
    journal={Journal of Machine Learning Research},
    volume={25},
    number={60},
    pages={1--8},
    year={2024}
  }


