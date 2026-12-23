.. _custom_ci_tests:

Custom independence tests
=========================

Register a test with ``register_ci_test(name, test_class)`` to use it from
Python without editing causal-learn. Choose a unique name. Registration
lasts for the current Python process and takes precedence over built-in names.

This example logs the queries that PC and FCI make. It inherits the
Fisher-Z calculation from ``FisherZ``, a subclass of ``CIT_Base``.

.. code-block:: python

    import numpy as np

    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import CIT, FisherZ, register_ci_test

    class LoggedFisherZ(FisherZ):
        def __call__(self, X, Y, condition_set=None):
            p = super().__call__(X, Y, condition_set)
            print(X, Y, condition_set, p)
            return p

    register_ci_test("logged_fisherz", LoggedFisherZ)

    data = np.random.default_rng(7).normal(size=(200, 3))
    test = CIT(data, "logged_fisherz")
    p = test(0, 1, [2])
    cg = pc(data, indep_test="logged_fisherz", show_progress=False)
    pag, edges = fci(data, independence_test_method="logged_fisherz",
                     show_progress=False)

The call ``test(0, 1, [2])`` tests whether columns 0 and 1 are independent
given column 2. Both ``None`` and an empty conditioning set request an
unconditional test. CDNOD accepts the registered name through ``indep_test``
and adds the context index as a column of the data.

Implementing a new test
-----------------------

For a new statistic, subclass ``causallearn.utils.cit.CIT_Base`` directly.
Call ``super().__init__(data, **kwargs)`` and set ``self.method`` to your
registered name. Implement ``__call__(self, X, Y, condition_set=None)`` to
read the indicated columns of ``self.data`` and return a single p-value in
[0, 1]. The registration function returns the registered class.

If you use the base class's cache, call
``self.check_cache_method_consistent(name, parameters_hash)`` to set
``self.method`` and record the test configuration. Include every setting that
affects the test result in the parameter fingerprint. Use a separate cache
file for each test and configuration. See
`cit.py <https://github.com/py-why/causal-learn/blob/main/causallearn/utils/cit.py>`_
for examples of cache keys and p-value storage.
