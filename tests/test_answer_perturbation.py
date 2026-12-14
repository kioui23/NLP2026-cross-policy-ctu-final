import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from answer_metrics import (
    answer_changed,
    answer_similarity,
    answer_perturbation,
)


class TestAnswerPerturbation(unittest.TestCase):

    def test_identical_answers(self):
        self.assertEqual(answer_perturbation("Paris", "Paris"), 0)

    def test_case_difference(self):
        self.assertEqual(answer_perturbation("Paris", "PARIS"), 0)

    def test_outer_whitespace(self):
        self.assertEqual(answer_perturbation("Paris", " Paris "), 0)

    def test_different_answers(self):
        self.assertGreater(answer_perturbation("Paris", "London"), 0)

    def test_both_empty(self):
        self.assertEqual(answer_perturbation("", ""), 0)

    def test_one_empty(self):
        self.assertEqual(answer_perturbation("Paris", ""), 1)

    def test_similarity_and_perturbation_sum_to_one(self):
        similarity = answer_similarity("Paris", "London")
        perturbation = answer_perturbation("Paris", "London")
        self.assertAlmostEqual(similarity + perturbation, 1.0)

    def test_answer_changed_normalization(self):
        self.assertFalse(answer_changed("Paris", " PARIS "))
        self.assertTrue(answer_changed("Paris", "London"))


if __name__ == "__main__":
    unittest.main()
