import unittest

import numpy as np

from melc_graph.dummy_data import generate_dummy_sample
from melc_graph.profiling import build_dataset_table, extract_cell_profiles
from melc_graph.segmentation import segment_cells


class TestSegmentationAndProfiling(unittest.TestCase):
    def test_watershed_segmentation_detects_cells(self):
        rng = np.random.default_rng(123)
        sample = generate_dummy_sample(
            patient_id="P01_melanoma",
            is_melanoma_case=True,
            n_stains=80,
            image_size=192,
            cells_per_sample=25,
            rng=rng,
        )
        mask = segment_cells(sample.stains[0], backend="watershed")
        self.assertEqual(mask.shape, (192, 192))
        n_detected = int(mask.max())
        self.assertGreaterEqual(n_detected, 10)

    def test_profile_extraction_and_common_stains(self):
        rng = np.random.default_rng(99)
        s1 = generate_dummy_sample("P01_melanoma", True, n_stains=82, image_size=160, cells_per_sample=20, rng=rng)
        s2 = generate_dummy_sample("P02_healthy", False, n_stains=80, image_size=160, cells_per_sample=20, rng=rng)

        m1 = segment_cells(s1.stains[0], backend="watershed")
        m2 = segment_cells(s2.stains[0], backend="watershed")

        df1 = extract_cell_profiles(s1, m1)
        self.assertIn("Propidium_iodide", df1.columns)
        self.assertIn("CD63", df1.columns)
        self.assertIn("x_um", df1.columns)

        table, common = build_dataset_table([s1, s2], [m1, m2])
        self.assertEqual(len(common), 80)
        self.assertGreater(len(table), 0)
        healthy_labels = table.loc[table["patient_id"] == "P02_healthy", "label"]
        self.assertTrue((healthy_labels == 0).all())


if __name__ == "__main__":
    unittest.main()
