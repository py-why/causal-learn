import hashlib
import json
import os
import tempfile
import unittest

import numpy as np
from networkx import DiGraph

from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import CIT, CIT_Base


class TestCITDataFingerprint(unittest.TestCase):
    def setUp(self):
        self.data = np.tile(
            np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]]), (250, 1)
        )

    def save_cache(self, data, path):
        test = CIT(data, 'fisherz', cache_path=path)
        result = test(0, 1)
        test.SAVE_CACHE_CYCLE_SECONDS = 0
        test.save_to_local_cache()
        return result

    def test_changed_undisplayed_values_reject_cached_results(self):
        changed = self.data.copy()
        changed[3:-3, 1] = changed[3:-3, 0]
        self.assertEqual(str(self.data), str(changed))
        self.assertLess(CIT(changed, 'fisherz')(0, 1), 0.05)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cache.json')
            self.assertGreater(self.save_cache(self.data, path), 0.05)
            with self.assertRaisesRegex(ValueError, 'Data hash mismatch'):
                pc(changed, 0.05, 'fisherz', cache_path=path, show_progress=False)

    def test_rounded_values_have_different_fingerprints(self):
        data = np.array([[1., 2.], [3., 4.]])
        changed = data.copy()
        changed[0, 0] = np.nextafter(1., 2.)
        self.assertEqual(str(data), str(changed))
        self.assertNotEqual(CIT_Base(data).data_hash, CIT_Base(changed).data_hash)

    def test_print_options_do_not_change_cache_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cache.json')
            result = self.save_cache(self.data, path)
            with np.printoptions(threshold=np.inf, precision=2):
                self.assertEqual(CIT(self.data, 'fisherz', cache_path=path)(0, 1), result)

    def test_memory_layout_does_not_change_fingerprint(self):
        for data in (self.data, self.data[::-1], self.data[:, ::-1]):
            with self.subTest(strides=data.strides):
                self.assertEqual(CIT_Base(data).data_hash,
                                 CIT_Base(np.ascontiguousarray(data)).data_hash)
                self.assertEqual(CIT_Base(data).data_hash,
                                 CIT_Base(np.asfortranarray(data)).data_hash)

    def test_shape_and_dtype_are_part_of_fingerprint(self):
        data = np.arange(12, dtype=np.float64).reshape(6, 2)
        self.assertNotEqual(CIT_Base(data).data_hash,
                            CIT_Base(data.reshape(4, 3)).data_hash)
        self.assertNotEqual(CIT_Base(data).data_hash,
                            CIT_Base(data.view(np.int64)).data_hash)
        self.assertNotEqual(CIT_Base(data).data_hash,
                            CIT_Base(data.astype(np.float32)).data_hash)

    def test_unchanged_data_reuses_persisted_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cache.json')
            result = self.save_cache(self.data, path)
            restored = CIT(self.data.copy(), 'fisherz', cache_path=path)
            self.assertIn('0;1', restored.pvalue_cache)
            self.assertEqual(restored(0, 1), result)

    def test_legacy_display_fingerprint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cache.json')
            self.save_cache(self.data, path)
            with open(path) as stream:
                cache = json.load(stream)
            cache['data_hash'] = hashlib.md5(str(self.data).encode('utf-8')).hexdigest()
            with open(path, 'w') as stream:
                json.dump(cache, stream)
            with self.assertRaisesRegex(ValueError, 'Regenerate the cache'):
                CIT(self.data, 'fisherz', cache_path=path)

    def test_kernel_methods_cannot_reuse_each_others_pvalues(self):
        data = self.data[:20]
        methods = ['kci', 'fastkci', 'rcit']
        with tempfile.TemporaryDirectory() as directory:
            for method in methods:
                path = os.path.join(directory, method + '.json')
                test = CIT(data, method, cache_path=path)
                key = test.get_formatted_XYZ_and_cachekey([0], [1], None)[-1]
                test.pvalue_cache[key] = 0.25
                test.SAVE_CACHE_CYCLE_SECONDS = 0
                test.save_to_local_cache()
                self.assertEqual(CIT(data, method, cache_path=path)(0, 1), 0.25)
                for other in set(methods) - {method}:
                    with self.subTest(method=method, other=other):
                        with self.assertRaisesRegex(ValueError, 'method'):
                            CIT(data, other, cache_path=path)

    def test_changed_parameters_or_missing_metadata_reject_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cache.json')
            test = CIT(self.data[:20], 'kci', cache_path=path, kernelX='Linear')
            test(0, 1)
            test.SAVE_CACHE_CYCLE_SECONDS = 0
            test.save_to_local_cache()
            with self.assertRaisesRegex(ValueError, 'parameters'):
                CIT(self.data[:20], 'kci', cache_path=path, kernelX='Gaussian')
            with open(path) as stream:
                saved = json.load(stream)
            self.assertEqual(saved, test.pvalue_cache)
            for key in ['method_name', 'parameters_hash']:
                with open(path, 'w') as stream:
                    json.dump({k: v for k, v in saved.items() if k != key}, stream)
                with self.assertRaises(ValueError):
                    CIT(self.data[:20], 'kci', cache_path=path, kernelX='Linear')

    def test_d_separation_depends_on_the_dag_not_just_the_placeholder(self):
        data = np.empty((0, 3))
        chain = DiGraph([(0, 1), (1, 2)])
        collider = DiGraph([(0, 1), (2, 1)])
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'oracle.json')
            test = CIT(data, 'd_separation', true_dag=chain, cache_path=path)
            self.assertEqual(test(0, 2), 0.)
            test.SAVE_CACHE_CYCLE_SECONDS = 0
            test.save_to_local_cache()
            reordered = DiGraph([(1, 2), (0, 1)])
            restored = CIT(data, 'd_separation', true_dag=reordered, cache_path=path)
            self.assertIn('0;2', restored.pvalue_cache)
            self.assertEqual(CIT(data, 'd_separation', true_dag=collider)(0, 2), 1.)
            with self.assertRaisesRegex(ValueError, 'parameters'):
                CIT(data, 'd_separation', true_dag=collider, cache_path=path)

    def test_missingness_correction_reuses_only_the_uncorrected_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cache.json')
            first = CIT(self.data, 'mc_fisherz', cache_path=path)
            p = first.mv_fisherz(0, 1)
            first.mv_fisherz.SAVE_CACHE_CYCLE_SECONDS = 0
            first.mv_fisherz.save_to_local_cache()
            second = CIT(self.data, 'mc_fisherz', cache_path=path)
            self.assertEqual(second.mv_fisherz.pvalue_cache['0;1'], p)


if __name__ == '__main__':
    unittest.main()
