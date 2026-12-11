"""Executable regression checks for the revision environment.

Run from repository root:
  PYTHONPATH=src:revision/scripts python -m unittest discover -s revision/tests -v
"""
import re
import unittest
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

from edge_priors import compute_edge_priors
from inference import load_rgb, to_tensor
from models import load_generators
from pep_pipeline import apply_pep
from run_cufs_pep_ablation import scores
from summarize_cufs_ablation import paired_test


class RevisionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.photo = load_rgb("eval_data/ffhq_test/ffhq_0000.png")
        cls.edges = compute_edge_priors(cls.photo)
        cls.image = to_tensor(cls.photo, "cpu")

    def test_both_checkpoints_load_and_parameter_count(self):
        a, b = load_generators("checkpoints/best_modelA.pt", "cpu")
        self.assertIsNotNone(a); self.assertIsNotNone(b)
        self.assertEqual(sum(p.numel() for p in a.parameters()), 11388028)
        self.assertEqual(sum(p.numel() for p in b.parameters()), 11388028)
        a2, b2 = load_generators("checkpoints/best_modelB.pt", "cpu")
        self.assertIsNone(a2); self.assertIsNotNone(b2)

    def test_preprocessing_and_edge_prior_shapes(self):
        self.assertEqual(self.photo.shape, (256, 256, 3))
        self.assertEqual(tuple(self.image.shape), (1, 3, 256, 256))
        self.assertTrue(torch.isfinite(self.image).all())
        self.assertGreaterEqual(float(self.image.min()), -1.0)
        self.assertLessEqual(float(self.image.max()), 1.0)
        self.assertEqual(tuple(self.edges.shape), (3, 256, 256))
        self.assertTrue(torch.isfinite(self.edges).all())
        self.assertGreaterEqual(float(self.edges.min()), 0.0)
        self.assertLessEqual(float(self.edges.max()), 1.0)

    def test_generator_output_dimension(self):
        net, _ = load_generators("checkpoints/best_modelA.pt", "cpu")
        with torch.no_grad(): out = net(self.image, self.edges.unsqueeze(0))
        self.assertEqual(tuple(out.shape), (1, 3, 256, 256))
        self.assertTrue(torch.isfinite(out).all())

    def test_pep_full_and_bypass_output(self):
        raw = np.full((256, 256, 3), 128, dtype=np.uint8)
        full = apply_pep(raw, self.photo, mode="static")
        no_photo_refs = apply_pep(raw, self.photo, mode="static", skip_stages={"guided_filter", "lab_hist_match"})
        self.assertEqual(full.shape, raw.shape); self.assertEqual(full.dtype, np.uint8)
        self.assertEqual(no_photo_refs.shape, raw.shape)

    def test_metric_values_and_pairing(self):
        identical = self.photo.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vals = scores(identical, identical, "test")
        for key in ("ssim_test", "canny_ssim_test", "sobel_magnitude_ssim_test"):
            self.assertAlmostEqual(vals[key], 1.0, places=5)
        self.assertTrue(np.isinf(vals["psnr_test"]))
        photos = {int(re.search(r"photo_(\d+)", p.name).group(1)) for p in Path("eval_data/cufs_real_photos").glob("*.jpg")}
        sketches = {int(re.search(r"sketch_(\d+)", p.name).group(1)) for p in Path("eval_data/cufs_real_sketches").glob("*.jpg")}
        self.assertEqual(photos, sketches); self.assertEqual(len(photos), 188)

    def test_paired_statistic_helper_is_finite(self):
        from numpy.random import default_rng
        result = paired_test([0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5], default_rng(7))
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["mean_paired_difference"], 0.1, places=6)
        self.assertTrue(np.isfinite(result["wilcoxon_p"]))
        self.assertLess(result["bootstrap_95ci_low"], result["bootstrap_95ci_high"])


if __name__ == "__main__":
    unittest.main()
