import tempfile
import unittest
from pathlib import Path

from melc_graph.config import DatasetConfig
from melc_graph.dummy_data import (
    generate_dummy_cohort,
    generate_dummy_sample,
    load_sample_npz,
    save_sample_npz,
)


class TestDummyData(unittest.TestCase):
    def test_generate_cohort_matches_paper_counts(self):
        cfg = DatasetConfig(
            n_patients=27,
            n_melanoma=20,
            n_healthy=7,
            min_stains=80,
            max_stains=85,
            image_size=128,
            cells_per_sample=15,
        )
        cohort = generate_dummy_cohort(cfg, seed=7)
        self.assertEqual(len(cohort), 27)
        self.assertEqual(sum(s.is_melanoma_case for s in cohort), 20)
        self.assertEqual(sum(not s.is_melanoma_case for s in cohort), 7)

        for sample in cohort:
            self.assertGreaterEqual(sample.stains.shape[0], 80)
            self.assertLessEqual(sample.stains.shape[0], 85)
            self.assertEqual(sample.stains.shape[1:], (128, 128))
            self.assertEqual(sample.roi_mask.shape, (128, 128))
            if not sample.is_melanoma_case:
                self.assertEqual(int(sample.roi_mask.sum()), 0)
            else:
                self.assertGreater(int(sample.roi_mask.sum()), 0)

    def test_npz_roundtrip(self):
        sample = generate_dummy_sample(
            patient_id="P01_melanoma",
            is_melanoma_case=True,
            n_stains=82,
            image_size=96,
            cells_per_sample=12,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_sample_npz(sample, Path(tmpdir))
            loaded = load_sample_npz(path)
            self.assertEqual(loaded.patient_id, sample.patient_id)
            self.assertEqual(loaded.is_melanoma_case, sample.is_melanoma_case)
            self.assertEqual(loaded.stain_names, sample.stain_names)
            self.assertEqual(loaded.stains.shape, sample.stains.shape)
            self.assertEqual(loaded.roi_mask.shape, sample.roi_mask.shape)


if __name__ == "__main__":
    unittest.main()
