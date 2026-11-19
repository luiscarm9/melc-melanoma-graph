import unittest
import warnings

import numpy as np
import pandas as pd

from melc_graph.config import GrandConfig
from melc_graph.graph_builder import build_spatial_adjacency
from melc_graph.hpo import SearchBound, bayesian_search
from melc_graph.metrics import compute_classification_metrics
from melc_graph.models.baselines import train_random_forest, train_xgboost
from melc_graph.models.grand import train_grand
from melc_graph.splits import stratified_patient_split


class TestModelsAndEvaluation(unittest.TestCase):
    def test_stratified_patient_split_constraints(self):
        rows = []
        for i in range(20):
            rows.append({"patient_id": f"M{i:02d}", "is_melanoma_case": 1})
        for i in range(7):
            rows.append({"patient_id": f"H{i:02d}", "is_melanoma_case": 0})
        df = pd.DataFrame(rows)
        split = stratified_patient_split(df, 0.70, 0.10, 0.20, seed=42)

        self.assertEqual(
            len(split.train_patients) + len(split.val_patients) + len(split.test_patients),
            27,
        )
        for group in (split.train_patients, split.val_patients, split.test_patients):
            self.assertTrue(any(p.startswith("M") for p in group))
            self.assertTrue(any(p.startswith("H") for p in group))

    def test_metrics_computation(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        res = compute_classification_metrics(y_true, y_prob)
        self.assertAlmostEqual(res["accuracy"], 1.0)
        self.assertAlmostEqual(res["f1"], 1.0)
        self.assertAlmostEqual(res["auroc"], 1.0)

    def test_tabular_baselines_run(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(80, 12)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.int64)
        _, rf_probs = train_random_forest(x[:60], y[:60], x[60:], seed=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, xgb_probs = train_xgboost(x[:60], y[:60], x[60:], seed=10)

        self.assertEqual(rf_probs.shape, (20,))
        self.assertEqual(xgb_probs.shape, (20,))
        self.assertTrue(((rf_probs >= 0) & (rf_probs <= 1)).all())
        self.assertTrue(((xgb_probs >= 0) & (xgb_probs <= 1)).all())

    def test_grand_training_and_early_stopping(self):
        rng = np.random.default_rng(7)
        n = 60
        coords = rng.uniform(0, 100, size=(n, 2)).astype(np.float32)
        labels = (coords[:, 0] > 50).astype(np.int64)
        feats = rng.normal(size=(n, 10)).astype(np.float32)
        feats[labels == 1, :3] += 1.0

        adj = build_spatial_adjacency(coords, n_neighbors=10)
        train_mask = np.zeros(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)
        train_mask[:40] = True
        val_mask[40:50] = True

        cfg = GrandConfig(epochs=25, patience=10, dropnode_rate=0.45, lr=0.003)
        _, probs, history = train_grand(
            feats, adj, labels, train_mask, val_mask, cfg=cfg, seed=7, device="cpu"
        )
        self.assertEqual(probs.shape, (n,))
        self.assertTrue(np.isfinite(probs).all())
        self.assertGreater(len(history["train_loss"]), 0)

    def test_bayesian_search_finds_optimum(self):
        bounds = [SearchBound("x", -2.0, 2.0)]
        best_params, best_score = bayesian_search(
            objective=lambda p: -((float(p["x"]) - 0.5) ** 2),
            bounds=bounds,
            max_no_improve=8,
            max_trials=20,
            n_init=4,
            seed=42,
        )
        self.assertIn("x", best_params)
        self.assertGreater(best_score, -0.5)


if __name__ == "__main__":
    unittest.main()
