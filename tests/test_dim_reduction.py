import unittest
import warnings

import numpy as np

from melc_graph.dim_reduction import reduce_node_features


class TestDimReduction(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(40, 25)).astype(np.float32)

    def test_none_preserves_shape(self):
        out = reduce_node_features(self.x, method="none")
        self.assertEqual(out.shape, self.x.shape)

    def test_umap_reduces_dimensions(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = reduce_node_features(self.x, method="umap", n_components=6, umap_n_neighbors=10)
        self.assertEqual(out.shape, (40, 6))
        self.assertTrue(np.isfinite(out).all())

    def test_tsne_reduces_dimensions(self):
        out = reduce_node_features(self.x, method="tsne", n_components=3, tsne_perplexity=10.0)
        self.assertEqual(out.shape, (40, 3))
        self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
