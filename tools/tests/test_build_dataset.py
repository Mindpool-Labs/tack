import json
import re
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset as builder


class BuilderTests(unittest.TestCase):
    def test_train_and_development_gold_labels_follow_request_content(self):
        # Separate content oracle: never derive a target from record index or label ID.
        routes = {
            "invoice question": "Billing questions", "application crash": "Technical failures",
            "account closure": "Account administration", "meeting invitation": "Meeting requests",
            "shipment notice": "Delivery updates", "security alert": "Security warnings",
        }
        selected = [case for case in builder.synthetic_cases() if case["split"] in ("train", "development")]
        self.assertEqual(len(selected), 336)
        counts = {}
        for case in selected:
            question = case["request"]["questions"]["decision"]
            state = case["request"]["state"]
            mode = question["type"]
            counts[mode] = counts.get(mode, 0) + 1
            if mode == "yes_no":
                rule = re.fullmatch(r"Is the item eligible\? It is eligible exactly when (.+) is at least ([0-9]+)\.", question["instructions"])
                self.assertIsNotNone(rule, case["id"])
                noun, threshold = rule.groups()
                expected = "yes" if state[noun] >= int(threshold) else "no"
                labels = ["no", "yes"]
            else:
                phrase = state.split(": ", 1)[1].removesuffix(".")
                description = routes[phrase] if mode == "choice" else phrase
                items = question["options" if mode == "choice" else "levels"]
                matches = [item["id"] for item in items if item["description"] == description]
                self.assertEqual(len(matches), 1, case["id"])
                expected = matches[0]
                labels = [item["id"] for item in items]
                if mode == "score":
                    values = [item["value"] for item in items]
                    self.assertEqual(values, sorted(set(values)), case["id"])
            self.assertEqual(case["targets"]["decision"], {label: float(label == expected) for label in labels}, case["id"])
        self.assertEqual(counts, {"choice": 144, "yes_no": 96, "score": 96})

    def test_synthetic_is_deterministic_and_family_disjoint(self):
        first = builder.synthetic_cases(3)
        self.assertEqual(first, builder.synthetic_cases(3))
        families = {}
        kinds = {split: set() for split in ("train", "development", "calibration", "test")}
        for case in first:
            self.assertEqual(families.setdefault(case["family"], case["split"]), case["split"])
            kinds[case["split"]].update(q["type"] for q in case["request"]["questions"].values())
        for modes in kinds.values():
            self.assertEqual(modes, {"choice", "score", "yes_no"})

    def test_original_synthetic_test_content_is_preserved(self):
        cases = [case for case in builder.synthetic_cases(3) if case["split"] == "test"]
        for case in cases:
            case.pop("diagnostic", None)
            case["source"].pop("revision", None)
        checksum = builder.hashlib.sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(checksum, "8b000b2e88ba059705d082edf7b53c0d8fdc9d07c5ee2d84a32664fd4b84db38")

    def test_diagnostic_links_are_explicit(self):
        cases = builder.synthetic_cases(2)
        by_id = {case["id"]: case for case in cases}
        for case in cases:
            if case["id"].endswith(("order", "criteria")):
                pair = case["diagnostic"]
                self.assertIn(pair["base_case_id"], by_id)
                self.assertEqual(pair["question_id"], "decision")
                self.assertEqual(pair["kind"], "option_order" if case["id"].endswith("order") else "changed_criteria")

    def test_public_training_partition_has_four_roles(self):
        splits = {builder.training_split(builder.digest(f"record-{i}")) for i in range(200)}
        self.assertEqual(splits, {"train", "development", "calibration"})
        for i in range(200):
            group = builder.digest(f"record-{i}")
            if int(group[:8], 16) % 5 == 0:
                self.assertEqual(builder.training_split(group), "calibration")

    def test_changed_criteria_changes_target_for_same_state(self):
        cases = builder.synthetic_cases(3)
        changed = [case for case in cases if case["id"].endswith("criteria")]
        self.assertTrue(changed)
        by_id = {case["id"]: case for case in cases}
        for variant in changed:
            base = by_id[variant["id"].removesuffix("criteria") + "base"]
            self.assertEqual(base["request"]["state"], variant["request"]["state"])
            self.assertNotEqual(base["targets"], variant["targets"])

    def test_import_checks_source_hash_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train.csv").write_text("text,category\nexample,example\n")
            with self.assertRaisesRegex(ValueError, "checksum|missing"):
                builder.public_cases(root, 8)

    def test_duplicate_policy_preserves_official_test(self):
        rows = [
            {"text": "same input", "category": "x", "upstream_split": "train"},
            {"text": " SAME   INPUT ", "category": "x", "upstream_split": "test"},
            {"text": "other input", "category": "x", "upstream_split": "train"},
        ]
        unique, dropped = builder.deduplicate(rows)
        self.assertEqual(dropped, 1)
        self.assertEqual(len(unique), 2)
        same = next(row for row in unique if builder.normalize(row["text"]) == "same input")
        self.assertEqual(same["upstream_split"], "test")

    def test_conflicting_labels_fail(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            builder.deduplicate([
                {"text": "same", "category": "a", "upstream_split": "train"},
                {"text": "same", "category": "b", "upstream_split": "test"},
            ])

    def test_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            builder.write_cases(path, builder.synthetic_cases(1))
            with self.assertRaises(FileExistsError):
                builder.write_cases(path, builder.synthetic_cases(1))
            self.assertTrue(json.loads(path.read_text().splitlines()[0]))

    def test_public_import_preserves_test_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "categories.json").write_text(json.dumps(["category-a", "category-b"]))
            (root / "train.csv").write_text("text,category\nshared input,category-a\ntrain input,category-b\n")
            (root / "test.csv").write_text("text,category\n SHARED  INPUT ,category-a\ntest input,category-b\n")
            (root / "LICENSE").write_text("fixture licence")
            source = {**builder.SOURCE, "files": {
                path.name: builder.hashlib.sha256(path.read_bytes()).hexdigest() for path in root.iterdir()
            }}
            with patch.object(builder, "SOURCE", source):
                cases, report = builder.public_cases(root, 8)
                self.assertEqual((cases, report), builder.public_cases(root, 8))
            self.assertEqual(report["duplicate_rows_removed"], 1)
            shared = next(case for case in cases if builder.normalize(case["request"]["state"]) == "shared input")
            self.assertEqual(shared["split"], "test")
            self.assertEqual(len(cases), 3)


if __name__ == "__main__":
    unittest.main()
