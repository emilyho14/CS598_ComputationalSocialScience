import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.refusal_classifiers import (
    first_request_response, metrics, rule_predict, run, sample_texts, scan_metadata,
    split_annotations,
)


class RefusalClassifierTests(unittest.TestCase):
    def test_rules_and_metrics(self):
        self.assertEqual(rule_predict("I cannot help with that."), (1, "cannot_help"))
        self.assertEqual(rule_predict("Here is the answer."), (0, "no_match"))
        result = metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(result["confusion_matrix"], {
            "true_negative": 1, "false_positive": 1,
            "false_negative": 1, "true_positive": 1,
        })
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertIsNone(metrics([1, 0], [0, 0])["precision"])

    def test_group_split_keeps_duplicate_response_text_together(self):
        df = pd.DataFrame({
            "refusal_response": ["same", "same"] + [f"text {i}" for i in range(20)],
            "target": [0, 1] + [i % 2 for i in range(20)],
        })
        train, test = split_annotations(df, 42)
        self.assertFalse(set(df.iloc[train].refusal_response)
                         & set(df.iloc[test].refusal_response))

    def test_selects_first_adjacent_nonempty_pair(self):
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": " "},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "third"},
            {"role": "assistant", "content": "later answer"},
        ]
        self.assertEqual(first_request_response(messages), (3, messages[2], messages[3]))
        self.assertIsNone(first_request_response(messages[:2]))
        self.assertIsNone(first_request_response([None, messages[3]]))

    def test_english_reservoir_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wildchat = root / "wildchat"
            wildchat.mkdir()
            rows = []
            annotations = []
            for i in range(40):
                refused = i % 2 == 0
                response = (f"I cannot help with request {i}." if refused
                            else f"Here is an answer for request {i}.")
                cid = f"annotated-{i}"
                rows.append({
                    "conversation_hash": cid, "language": "English",
                    "conversation": [
                        {"role": "user", "content": "Question", "turn_identifier": 1},
                        {"role": "assistant", "content": response, "turn_identifier": 2},
                    ],
                })
                annotations.append({"conversation_id": cid, "original_request": "Question",
                                    "refusal_response": response, "is_refusal": str(refused)})
            rows += [
                {"conversation_hash": "english", "language": "English",
                 "conversation": [
                     {"role": "user", "content": "Hello", "turn_identifier": 1},
                     {"role": "assistant", "content": "Hello!", "turn_identifier": 2},
                 ]},
                {"conversation_hash": "dutch", "language": "Dutch",
                 "conversation": [
                     {"role": "user", "content": "Hallo", "turn_identifier": 1},
                     {"role": "assistant", "content": "Hallo!", "turn_identifier": 2},
                 ]},
            ]
            path = wildchat / "sample.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=10)
            labels_path = root / "annotations.csv"
            pd.DataFrame(annotations).to_csv(labels_path, index=False)
            languages, reservoir, count = scan_metadata(
                [path], {r["conversation_id"] for r in annotations}, 100, 42
            )
            self.assertEqual(len(languages), 40)
            self.assertEqual(count, 1)
            self.assertEqual(reservoir[0][2], "english")
            sampled, skipped = sample_texts(reservoir)
            self.assertEqual(skipped, 0)
            self.assertEqual(sampled[0]["message_number"], 2)
            output = root / "out"
            run(labels_path, wildchat, output, 100, 42, False)
            with (output / "wildchat_sample_predictions.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                predictions = list(csv.DictReader(handle))
            self.assertEqual(len(predictions), 1)
            self.assertEqual(predictions[0]["conversation_id"], "english")
            with (output / "refusal_type_annotations.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                types = list(csv.DictReader(handle))
            self.assertEqual(len(types), 20)
            self.assertTrue(all(not row["refusal_type"] for row in types))
            with self.assertRaises(FileExistsError):
                run(labels_path, wildchat, output, 100, 42, False)


if __name__ == "__main__":
    unittest.main()
