import unittest
import warnings

from melc_graph.config import DatasetConfig, ExperimentConfig, GrandConfig
from melc_graph.pipeline import run_benchmark


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_table1_benchmark_runs_on_dummy_data(self):
        cfg = ExperimentConfig(
            seed=42,
            dataset=DatasetConfig(
                n_patients=27,
                n_melanoma=20,
                n_healthy=7,
                min_stains=80,
                max_stains=85,
                image_size=128,
                cells_per_sample=20,
            ),
            grand=GrandConfig(
                epochs=15,
                patience=8,
                dropnode_rate=0.45,
                lr=0.003,
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            results = run_benchmark(cfg, device="cpu")

        self.assertEqual(len(results), 8)
        expected_embeddings = {
            "Tabular - XGBoost",
            "Tabular - Random Forest",
            "Graph - Feature Neighbourhood",
            "Graph - Spatial Neighbourhood",
        }
        self.assertEqual(set(results["embedding"]), expected_embeddings)
        for col in ("accuracy", "f1_score"):
            self.assertTrue(results[col].notna().all())
            self.assertTrue(((results[col] >= 0.0) & (results[col] <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
