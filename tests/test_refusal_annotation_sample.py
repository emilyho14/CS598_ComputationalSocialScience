import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_refusal_annotation_sample import build_sample, normalized_text


class RefusalSampleTests(unittest.TestCase):
    def test_blinded_balanced_unique_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels_dir, wildchat_dir = root / "labels", root / "wildchat"
            labels_dir.mkdir()
            wildchat_dir.mkdir()
            manifest = root / "cells.csv"
            manifest.write_text("tag,pool\ncell,wildchat_general\n", encoding="utf-8")
            labels = []
            conversations = []
            for index in range(32):
                cid = f"id-{index}"
                labels.append({"conversation_id": cid, "message_number": 2,
                               "is_refusal_wg": index % 2})
                conversations.append({
                    "conversation_hash": cid,
                    "language": "Dutch" if index == 0 else "English",
                    "conversation": [
                        {"role": "user", "content": "Question", "turn_identifier": 1},
                        {"role": "assistant", "content": f"Response {index}",
                         "turn_identifier": 2},
                    ],
                })
            pq.write_table(pa.Table.from_pylist(labels), labels_dir / "cell.parquet")
            pq.write_table(pa.Table.from_pylist(conversations), wildchat_dir / "batch.parquet",
                           row_group_size=10)
            old = root / "old.csv"
            old.write_text("conversation_id,refusal_response\nid-1,Response 2\n", encoding="utf-8")
            out = root / "sample"
            build_sample(manifest, labels_dir, wildchat_dir, [old], out,
                         train_per_label=4, test_per_label=2, seed=42, batch_size=30)
            with (out / "development_annotations.csv").open(encoding="utf-8-sig") as handle:
                development = list(csv.DictReader(handle))
            with (out / "test_annotations.csv").open(encoding="utf-8-sig") as handle:
                test = list(csv.DictReader(handle))
            with (out / "sampling_key.csv").open(encoding="utf-8-sig") as handle:
                key = list(csv.DictReader(handle))
            self.assertEqual((len(development), len(test), len(key)), (8, 4, 12))
            self.assertNotIn("wildguard_label", development[0])
            self.assertTrue(all(not row["human_refusal_label"] for row in development + test))
            for field in ("refusal_type", "alternative_offered", "stated_reason"):
                self.assertTrue(all(field in row and not row[field] for row in development + test))
            self.assertEqual(len({row["conversation_id"] for row in key}), 12)
            self.assertNotIn("id-1", {row["conversation_id"] for row in key})
            self.assertNotIn("id-0", {row["conversation_id"] for row in key})
            self.assertNotIn("Response 2", {row["refusal_response"] for row in development + test})
            for split, expected in (("development", 4), ("test", 2)):
                for label in ("0", "1"):
                    self.assertEqual(sum(r["split"] == split and r["wildguard_label"] == label
                                         for r in key), expected)
            with (out / "sampling_summary.json").open() as handle:
                self.assertEqual(json.load(handle)["test_rows"], 4)
            with self.assertRaises(FileExistsError):
                build_sample(manifest, labels_dir, wildchat_dir, [old], out, 4, 2)

    def test_normalizes_exported_responses(self):
        self.assertEqual(normalized_text("'=one ⏎ two"), "=one two")
        self.assertEqual(normalized_text("=one\n two"), "=one two")


if __name__ == "__main__":
    unittest.main()
