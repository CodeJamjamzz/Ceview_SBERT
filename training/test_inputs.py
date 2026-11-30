"""Offline checks for the two-input CSV and inference contract."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from model.inference import predict_business
from model.model import get_model
from model.preprocessing import (CSV_COLUMNS, TOURISM_CATEGORIES, TourismDataset, load_data_from_csv,
                                 prepare_inputs, split_records, tokenize_inputs, validate_labels)
from training.test_experiments import TinyBackbone


class InputTests(unittest.TestCase):
    def tokenizer(self):
        return Mock(return_value={"input_ids": torch.ones((1, 3), dtype=torch.long),
                                  "attention_mask": torch.ones((1, 3), dtype=torch.long)})

    def write_csv(self, folder, labels="Coastal & Island;Adventure & Nature"):
        path = Path(folder) / "businesses.csv"
        row = dict.fromkeys(CSV_COLUMNS.values(), "Example")
        row[CSV_COLUMNS["name"]] = "Coastal Business"
        row[CSV_COLUMNS["services"]] = "Boat tours, kayak rentals"
        row[CSV_COLUMNS["split"]] = "Testing"
        row[CSV_COLUMNS["experience"]] = "Explore islands\nand watch wildlife"
        row["Website Links"] = "https://excluded.example"
        if labels is not None:
            row["labels"] = labels
        # Match the supplied multiline header and quoted multiline values.
        row["\n" + CSV_COLUMNS["experience"] + "\r\n"] = row.pop(CSV_COLUMNS["experience"])
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_csv_story_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            row = load_data_from_csv(self.write_csv(folder))[0]
        self.assertIn("Coastal Business", row["business_story"])
        self.assertIn("Explore islands\nand watch wildlife", row["business_story"])
        self.assertNotIn("https://", row["business_story"])
        self.assertNotIn("Testing", row["business_story"])
        self.assertEqual(row["services"], "Boat tours, kayak rentals")
        self.assertEqual(row["labels"], ["Coastal & Island", "Adventure & Nature"])

    def test_missing_labels_are_not_out_of_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_csv(folder, labels=None)
            with self.assertRaisesRegex(ValueError, "labels"):
                load_data_from_csv(path)
            self.assertNotIn("labels", load_data_from_csv(path, require_labels=False)[0])
            for labels in ("", "Unknown", "OUT_OF_SCOPE;Coastal & Island"):
                with self.subTest(labels=labels), self.assertRaises(ValueError):
                    load_data_from_csv(self.write_csv(folder, labels))

    def test_input_validation(self):
        for story, services in (("", ["Tours"]), (None, "Tours"), ("Story", []),
                                ("Story", [""]), ("Story", [1]), ("Story", None)):
            with self.subTest(story=story, services=services), self.assertRaises(ValueError):
                prepare_inputs(story, services)
        self.assertEqual(prepare_inputs(" Story ", [" Tours ", "Rooms"]), ("Story", "Tours, Rooms"))
        with self.assertRaises(ValueError):
            validate_labels([])

    def test_binary_category_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_csv(folder, labels=None)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            row.update({category: "0" for category in TOURISM_CATEGORIES[:-1]})
            row["Adventure & Nature"] = "1"
            row["Accommodation & Staycation"] = "1"

            def write_row():
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)

            write_row()
            self.assertEqual(load_data_from_csv(path)[0]["labels"],
                             ["Adventure & Nature", "Accommodation & Staycation"])
            for invalid in ("", "yes", "2"):
                row["Adventure & Nature"] = invalid
                write_row()
                with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                    load_data_from_csv(path)
            row["Adventure & Nature"] = "0"
            row["Accommodation & Staycation"] = "0"
            write_row()
            with self.assertRaisesRegex(ValueError, "reviewed labels"):
                load_data_from_csv(path)
            row["OUT_OF_SCOPE"] = "1"
            write_row()
            self.assertEqual(load_data_from_csv(path)[0]["labels"], ["OUT_OF_SCOPE"])
            row["Adventure & Nature"] = "1"
            write_row()
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                load_data_from_csv(path)
            del row["Coastal & Island"]
            write_row()
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_data_from_csv(path)

    def test_dataset_and_inference_use_same_two_fields(self):
        tokenizer = self.tokenizer()
        row = {"business_story": "Story", "services": ["Tours", "Rooms"],
               "labels": ["Adventure & Nature", "Accommodation & Staycation"]}
        with patch("model.preprocessing.AutoTokenizer.from_pretrained", return_value=tokenizer):
            item = TourismDataset([row])[0]
        encoded = tokenize_inputs(tokenizer, row["business_story"], row["services"])
        self.assertEqual(set(item) - {"labels"}, set(encoded))
        self.assertEqual(len(encoded), 4)
        for key in encoded:
            torch.testing.assert_close(item[key], encoded[key][0])
        self.assertEqual(item["labels"].tolist(), [0, 1, 0, 0, 0, 0, 1, 0])
        self.assertEqual([call.args[0] for call in tokenizer.call_args_list],
                         ["Story", "Tours, Rooms", "Story", "Tours, Rooms"])

    @patch("model.model.AutoModel.from_pretrained", side_effect=lambda *a, **k: TinyBackbone())
    def test_inference_architectures_and_dimensions(self, mocked):
        for architecture in ("A", "B", "C", "D", "E", "F"):
            model = get_model(architecture)
            expected_features = model.sbert.config.hidden_size if architecture == "F" else 2 * model.sbert.config.hidden_size
            self.assertEqual(model.classifier[0].in_features, expected_features)
            tokenizer = self.tokenizer()
            result = predict_business(model, tokenizer, "Story", ["Tours"], threshold=[0.5] * 8)
            self.assertEqual(len(result["scores"]), 8)
            self.assertTrue(all(0 <= score <= 1 for score in result["scores"].values()))
            output = model(**tokenize_inputs(tokenizer, "Story", ["Tours"]))
            expected = output.sigmoid() if architecture in ("A", "D", "E", "F") else output
            torch.testing.assert_close(torch.tensor(list(result["scores"].values())), expected[0])

    def test_explicit_splits_and_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_csv(folder, labels=None)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            row.pop(CSV_COLUMNS["split"])
            row.update({c: "0" for c in TOURISM_CATEGORIES[:-1]})
            row["Out of Scope"] = "1"
            rows = [{**row, "Business name": split, "split": split}
                    for split in ("train", "val", "test", "excluded_duplicate")]
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            records = load_data_from_csv(path)
            self.assertEqual(records[0]["labels"], ["OUT_OF_SCOPE"])
            pools = split_records(records)
            self.assertEqual([len(pool) for pool in pools], [1, 1, 1])
            self.assertEqual([pool[0]["split"] for pool in pools], ["train", "val", "test"])
            records[1]["business_name"] = " TRAIN "
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                split_records(records)

    def records(self):
        records = [{"business_name": f"Business {i}", "split": "Only training",
                    "labels": ["Coastal & Island" if i % 2 else "Adventure & Nature"]}
                   for i in range(40)]
        records.append({**records[0], "business_name": " BUSINESS 0 "})
        records.append({"business_name": "Held out", "split": "Testing",
                        "labels": ["OUT_OF_SCOPE"]})
        return records

    def test_split_keeps_test_and_duplicate_businesses_separate(self):
        records = self.records()
        train, validation, test = split_records(records)
        self.assertEqual(test, [records[-1]])
        names = lambda rows: {r["business_name"].strip().casefold() for r in rows}
        self.assertFalse(names(train) & names(validation))
        self.assertFalse(names(train + validation) & names(test))
        self.assertEqual(len(train) + len(validation) + len(test), len(records))
        self.assertEqual(split_records(records), (train, validation, test))
        records.append({**records[0], "split": "Testing"})
        with self.assertRaisesRegex(ValueError, "both training and testing"):
            split_records(records)

    def test_split_balances_every_label_proportionally(self):
        records = []
        labels = ["Coastal & Island", "Adventure & Nature", "Cultural & Heritage"]
        for index in range(100):
            record_labels = [labels[index % len(labels)]]
            if index % 5 == 0:
                record_labels.append("Culinary & Gastronomy")
            records.append({"business_name": f"Business {index}",
                            "split": "Only training", "labels": record_labels})
        records.append({"business_name": "Held out", "split": "Testing",
                        "labels": ["OUT_OF_SCOPE"]})

        _, validation, _ = split_records(records)
        self.assertEqual(len(validation), 10)
        for label in labels + ["Culinary & Gastronomy"]:
            total = sum(label in row["labels"] for row in records[:-1])
            observed = sum(label in row["labels"] for row in validation)
            self.assertLessEqual(abs(observed - total * 0.1), 1)

if __name__ == "__main__":
    unittest.main()
