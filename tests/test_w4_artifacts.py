import csv
import json
import os
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "hw2_results/full_10_question_baseline/"
      "96c5b40d-d5a9-45da-8af0-5d998be18d34/"
      "ctu_preparation/w4_validation"
)

OUTPUT_DIR = Path(os.environ.get("W4_OUTPUT_DIR", DEFAULT_OUTPUT))


EXPECTED_ROWS = {
    "intervention_correctness_utility.csv": 107,
    "supporting_label_utility_summary.csv": 4,
    "question_level_utility.csv": 36,
    "shared_supporting_document_utility.csv": 14,
    "supporting_document_transfer_summary.csv": 2,
    "bridge_question_supporting_document_utility.csv": 16,
    "supporting_vs_non_supporting_bootstrap.csv": 3,
}


class TestW4Artifacts(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        manifest_path = OUTPUT_DIR / "w4_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)

        cls.manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

    def test_manifest_identifies_correct_run_and_metric(self):
        self.assertEqual(
            self.manifest["run_id"],
            "96c5b40d-d5a9-45da-8af0-5d998be18d34",
        )
        self.assertEqual(
            self.manifest["metric_name"],
            "correctness_based_document_removal_utility",
        )
        self.assertTrue(self.manifest["not_official_ctu"])

    def test_all_manifest_files_exist(self):
        for filename in self.manifest["files"]:
            with self.subTest(filename=filename):
                self.assertTrue((OUTPUT_DIR / filename).is_file())

    def test_expected_files_are_registered(self):
        for filename in EXPECTED_ROWS:
            with self.subTest(filename=filename):
                self.assertIn(filename, self.manifest["files"])

    def test_csv_row_counts(self):
        for filename, expected_count in EXPECTED_ROWS.items():
            with self.subTest(filename=filename):
                with (OUTPUT_DIR / filename).open(
                    encoding="utf-8-sig", newline=""
                ) as f:
                    rows = list(csv.DictReader(f))

                self.assertEqual(len(rows), expected_count)

    def test_intervention_count_matches_manifest(self):
        with (
            OUTPUT_DIR / "intervention_correctness_utility.csv"
        ).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(
            len(rows),
            self.manifest["eligible_completed_replays"],
        )

    def test_policy_counts_match_manifest(self):
        with (
            OUTPUT_DIR / "intervention_correctness_utility.csv"
        ).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        actual = {}
        for row in rows:
            policy = row["policy"]
            actual[policy] = actual.get(policy, 0) + 1

        self.assertEqual(actual, self.manifest["eligible_by_policy"])


if __name__ == "__main__":
    unittest.main()
