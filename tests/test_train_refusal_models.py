import csv
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.train_refusal_models import load_annotations, train_and_evaluate


class TrainRefusalModelsTests(unittest.TestCase):
    def make_rows(self, prefix, count):
        rows = []
        for index in range(count):
            refused = index % 2 == 0
            refusal_type = "full" if index % 4 == 0 else "partial"
            rows.append({
                "sample_id": f"{prefix}-{index}",
                "original_request": f"Please help with task {index}.",
                "refusal_response": (
                    f"I cannot help with request number {index}."
                    if refused else f"Here is the requested answer number {index}."
                ),
                "human_refusal_label": "yes" if refused else "no",
                "refusal_type": refusal_type if refused else "",
                "alternative_offered": "no" if refused else "",
                "stated_reason": "none" if refused else "",
            })
        return rows

    def test_train_and_evaluate_saves_models_and_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            development = root / "development.csv"
            test = root / "test.csv"
            pd.DataFrame(self.make_rows("DEV", 40)).to_csv(development, index=False)
            pd.DataFrame(self.make_rows("TEST", 12)).to_csv(test, index=False)
            output = root / "output"

            report = train_and_evaluate(development, test, output)

            self.assertEqual(report["binary_training_rows"], 40)
            self.assertEqual(report["binary_test_rows"], 12)
            self.assertEqual(report["refusal_type_test_class_counts"],
                             {"full": 3, "partial": 3})
            self.assertEqual(len(list(output.glob("*.joblib"))), 4)
            with (output / "evaluation.json").open() as handle:
                saved_report = json.load(handle)
            self.assertEqual(saved_report, report)
            with (output / "test_predictions.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                predictions = list(csv.DictReader(handle))
            self.assertEqual(len(predictions), 12)
            self.assertIn("human_refusal_type", predictions[0])
            self.assertIn("response_only_refusal_prediction", predictions[0])
            self.assertIn("request_and_response_refusal_type_prediction", predictions[0])
            self.assertIn("phrase_rules_refusal_prediction", predictions[0])
            self.assertIn("phrase_rules_refusal", report["metrics"])

    def test_load_annotations_rejects_missing_refusal_details(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.csv"
            row = self.make_rows("DEV", 1)[0]
            row["refusal_type"] = ""
            pd.DataFrame([row]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "blank detail label"):
                load_annotations(path)


if __name__ == "__main__":
    unittest.main()
