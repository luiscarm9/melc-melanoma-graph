import unittest

import numpy as np
import pandas as pd

from melc_graph.graph_builder import (
    build_cohort_graph,
    build_feature_adjacency,
    build_spatial_adjacency,
)


class TestGraphBuilder(unittest.TestCase):
    def test_feature_graph_kendall_symmetry_and_degree(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(25, 20)).astype(np.float32)
        adj = build_feature_adjacency(x, n_neighbors=10, metric="kendall")
        self.assertEqual(adj.shape, (25, 25))
        self.assertEqual((adj - adj.T).nnz, 0)
        self.assertEqual(float(adj.diagonal().sum()), 0.0)
        degrees = np.asarray(adj.sum(axis=1)).ravel()
        self.assertTrue((degrees >= 10).all())

    def test_spatial_graph_symmetry_and_degree(self):
        rng = np.random.default_rng(1)
        coords = rng.uniform(0, 100, size=(30, 2)).astype(np.float32)
        adj = build_spatial_adjacency(coords, n_neighbors=10)
        self.assertEqual(adj.shape, (30, 30))
        self.assertEqual((adj - adj.T).nnz, 0)
        degrees = np.asarray(adj.sum(axis=1)).ravel()
        self.assertTrue((degrees >= 10).all())

    def test_cohort_graph_isolates_patients(self):
        rng = np.random.default_rng(2)
        n_per_patient = 15
        rows = []
        for pid in ["P01", "P02"]:
            for i in range(n_per_patient):
                row = {
                    "patient_id": pid,
                    "x_um": float(rng.uniform(0, 50)),
                    "y_um": float(rng.uniform(0, 50)),
                    "label": int(pid == "P01" and i < 5),
                }
                for f in range(8):
                    row[f"stain_{f}"] = float(rng.normal())
                rows.append(row)
        df = pd.DataFrame(rows)
        feature_cols = [f"stain_{f}" for f in range(8)]

        g_spatial = build_cohort_graph(df, feature_cols, graph_type="spatial", n_neighbors=10)
        g_feature = build_cohort_graph(df, feature_cols, graph_type="feature", n_neighbors=10)

        for graph in (g_spatial, g_feature):
            self.assertEqual(graph.adjacency.shape, (30, 30))
            cross_block = graph.adjacency[:15, 15:].nnz
            self.assertEqual(cross_block, 0)


if __name__ == "__main__":
    unittest.main()
