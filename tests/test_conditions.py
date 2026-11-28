"""Kiểm tra hồi quy cho bóng đổ, can thiệp nhiễu và nhất quán triển khai."""
import sys
from pathlib import Path
import unittest
import tempfile
from contextlib import redirect_stdout
import io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cv2
import numpy as np
from _conditions import degrade
from bienso.binarize import BinParams, binarize
from bienso.illumination import apply_illumination, field_hard_shadow
from bienso.robust import noise_sigma, collect_hypotheses, recognize_robust, select_hypotheses
from bienso.pipeline import METHODS, load_params
from bienso.recognize import CharClassifier


def sample_plate():
    g = np.full((160, 240), 220, np.uint8)
    cv2.putText(g, "59X1", (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 30, 4)
    cv2.putText(g, "23456", (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 30, 4)
    return g


class ConditionsTests(unittest.TestCase):
    def test_evaluation_summary_preserves_paired_images_and_plate_groups(self):
        import pandas as pd
        import evaluate_conditions as evaluation
        methods = ["baseline_otsu", "proposed", "ref_sauvola", "closing_sauvola",
                   "proposed_augmented", "robust_legacy", "robust"]
        rows = [dict(cond=cond, tier="1_nhe", method=method, id=f"image-{i}", gt="59X1-01234",
                     exact=float(i % 2), char_acc=.8, repeat=repeat)
                for cond in evaluation.CONDITIONS for method in methods for i in range(2) for repeat in range(2)]
        complete = pd.DataFrame([r for r in rows if r["repeat"] == 0 or r["cond"] in evaluation.STOCHASTIC])
        manifest = pd.DataFrame({"id": ["image-0", "image-1"]})
        evaluation.validate_results(complete, manifest, 2)
        with self.assertRaises(ValueError):
            evaluation.validate_results(complete.iloc[:-1], manifest, 2)
        with self.assertRaises(ValueError):
            evaluation.validate_results(pd.concat([complete, complete.iloc[:1]]), manifest, 2)
        original = evaluation.OUT
        try:
            with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                evaluation.OUT = Path(directory)
                evaluation.summarize(pd.DataFrame(rows))
                summary = pd.read_csv(evaluation.OUT / "e5_by_tier_ci95.csv")
                self.assertTrue((summary.n_images == 2).all())
                self.assertTrue((summary.n_plate_groups == 1).all())
                self.assertTrue((summary.exact == .5).all())
                self.assertTrue((summary.exact_ci_low == .5).all())
                paired = pd.read_csv(evaluation.OUT / "e5_paired_differences.csv")
                self.assertTrue((paired.delta_exact == 0).all())
        finally:
            evaluation.OUT = original

    def test_shadow_recovery_against_known_ink(self):
        g = sample_plate()
        dark = apply_illumination(g, field_hard_shadow(g.shape, .25))
        gt = g < 100
        def iou(method):
            pred = binarize(dark, BinParams(method=method)).binary > 0
            return (pred & gt).sum() / (pred | gt).sum()
        self.assertLess(iou("otsu"), .3)
        self.assertGreater(iou("closing_sauvola"), .85)
        self.assertGreater(iou("proposed"), .9)

    def test_noise_is_reproducible_but_independent_across_images_and_repeats(self):
        g = sample_plate()
        a = degrade(g, "dark_015", "plate-A", 0)
        np.testing.assert_array_equal(a, degrade(g, "dark_015", "plate-A", 0))
        self.assertFalse(np.array_equal(a, degrade(g, "dark_015", "plate-B", 0)))
        self.assertFalse(np.array_equal(a, degrade(g, "dark_015", "plate-A", 1)))

    def test_no_nan_on_constant_black_and_tiny_noise_estimation(self):
        self.assertEqual(noise_sigma(np.zeros((2, 2), np.uint8)), 0)
        for value in (0, 255):
            g = np.full((160, 240), value, np.uint8)
            result = binarize(g, BinParams(method="closing_sauvola"))
            self.assertTrue(np.isfinite(result.steps["3_phan_xa_R"]).all())
            self.assertEqual(result.binary.dtype, np.uint8)

    def test_cached_candidate_selection_matches_deployment(self):
        # Cùng thứ tự và cách bỏ phiếu ở đường đánh giá lẫn đường dùng trong app.
        cv2.setNumThreads(1)
        load_params(ROOT / "configs" / "params.json")
        c = CharClassifier.load(ROOT / "models" / "char_svm.pkl")
        g = sample_plate()
        hs, _ = collect_hypotheses(g, c, METHODS)
        for profile in ("legacy", "hybrid", "compact"):
            a, b, conf, *_ = select_hypotheses(hs, profile)
            actual = recognize_robust(g, c, METHODS, profile=profile)
            self.assertEqual((actual.line1, actual.line2), (a, b))
            self.assertAlmostEqual(actual.conf, conf)


if __name__ == "__main__":
    unittest.main()
