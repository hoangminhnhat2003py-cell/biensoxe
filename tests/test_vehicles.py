import sys
from pathlib import Path
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bienso.dataset import CLASSES, is_valid_moto_plate, is_valid_plate_text
from bienso.geometry import rectify_plate
from bienso.recognize import CharClassifier
from bienso.robust import Hypothesis, select_hypotheses
from bienso.segment import SegParams, segment
from bienso.vehicles import is_valid_car_plate, split_car_text


class VehicleTests(unittest.TestCase):
    def test_three_character_car_prefix_does_not_change_motorcycle_dataset_filter(self):
        self.assertTrue(is_valid_car_plate("73A", "14953"))
        self.assertTrue(is_valid_plate_text("73A", "14953"))
        self.assertFalse(is_valid_moto_plate("73A", "14953"))
        self.assertEqual(split_car_text("73A14953"), ("73A", "14953"))
        self.assertIsNone(split_car_text("73-14953"))

    def test_single_line_decoder_one_or_two_letters_and_leading_zeros(self):
        classifier = CharClassifier(classes=CLASSES)
        for text, prefix, serial in (("73A14953", "73A", "14953"),
                                     ("51LD00584", "51LD", "00584")):
            scores = np.zeros((len(text), len(CLASSES)))
            for i, char in enumerate(text):
                scores[i, CLASSES.index(char)] = 10
            a, b, _ = classifier.decode_single_line(scores)
            self.assertEqual((a, b), (prefix, serial))

    def test_single_line_keeps_wide_car_glyphs_and_ignores_punctuation(self):
        binary = np.zeros((160, 760), np.uint8)
        for i in range(8):
            cv2.rectangle(binary, (15+90*i, 40), (80+90*i, 120), 255, 7)
        cv2.rectangle(binary, (105, 135), (110, 140), 255, -1)
        chars, _ = segment(binary, SegParams(layout="single_line"))
        self.assertEqual(len(chars), 8)
        self.assertTrue(all(char.w >= 65 for char in chars))

    def test_auto_voting_does_not_prefer_truncated_motorcycle_plate(self):
        image = np.zeros((160, 240), np.uint8)
        def h(prefix, serial, score):
            return Hypothesis("goc", "de_xuat", prefix, serial, score, True, [], image, image)
        complete = h("54S8", "5489", 1)
        short = h("54B", "5489", 10)
        self.assertEqual(select_hypotheses([complete, short], "legacy")[:2], ("54S8", "5489"))
        car = h("73A", "14953", 1)
        self.assertEqual(select_hypotheses([car], "legacy", "car")[:2], ("73A", "14953"))

    def test_rectification_requires_a_plausible_tilted_plate_boundary(self):
        gray = np.full((200, 240), 40, np.uint8)
        quad = np.int32([[53, 16], [221, 49], [193, 185], [16, 153]])
        cv2.fillConvexPoly(gray, quad, 225)
        result = rectify_plate(gray)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.corners, quad, atol=2)
        self.assertGreater(result.displacement, .1)
        self.assertIsNone(rectify_plate(np.full((160, 240), 0, np.uint8)))

    def test_balanced_car_voting_does_not_count_duplicate_processing_as_independent(self):
        # Hai kernel cùng họ tạo cùng một lỗi, lặp ở nhiều biến thể ảnh. Hai
        # họ độc lập còn lại cùng hỗ trợ một chuỗi khác; không ghi cứng ký tự.
        blank = np.zeros((160, 240), np.uint8)
        alternate = np.full((160, 240), 255, np.uint8)
        hyps = []
        for variant in ("goc", "tuong_phan", "khu_nhieu", "lam_net", "lam_net_manh"):
            for method in ("de_xuat", "de_xuat_s_lon"):
                hyps.append(Hypothesis(variant, method, "51H", "01234", 2, True, [], blank, blank))
            for method in ("otsu", "sauvola"):
                hyps.append(Hypothesis(variant, method, "51A", "01234", 1, True, [], alternate, blank))
        self.assertEqual(select_hypotheses(hyps, "car_balanced", "car")[:2], ("51A", "01234"))
        self.assertEqual(select_hypotheses(hyps, "car_raw_consensus", "car")[:2], ("51A", "01234"))


if __name__ == "__main__":
    unittest.main()
