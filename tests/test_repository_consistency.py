import csv
import json
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def output_units(path):
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
    dense = [
        layer.get("config", {}).get("units")
        for layer in config.get("config", {}).get("layers", [])
        if layer.get("class_name") == "Dense"
    ]
    return dense[-1]

class TestEcoSortRepository(unittest.TestCase):
    def test_active_model_class_consistency(self):
        artifacts = ROOT / "app/artifacts"
        classes = json.loads((artifacts / "class_names.json").read_text())
        metadata = json.loads((artifacts / "model_metadata.json").read_text())
        self.assertEqual(classes, metadata["classes"])
        self.assertEqual(output_units(artifacts / "ecosort_resin_classifier.keras"), 6)

    def test_threshold_and_metrics(self):
        threshold = json.loads((ROOT / "app/artifacts/decision_threshold.json").read_text())
        metrics = json.loads((ROOT / "results/resin_classifier/test_metrics.json").read_text())
        metadata = json.loads((ROOT / "app/artifacts/model_metadata.json").read_text())
        self.assertAlmostEqual(threshold["threshold"], 0.625, places=6)
        self.assertEqual(metrics, metadata["test_metrics"])
        self.assertEqual(metrics["test_images"], 30)

    def test_local_manifest_and_corrections(self):
        rows = read_csv(ROOT / "data/local_collection/sample_manifest.csv")
        self.assertEqual(len(rows), 450)
        self.assertEqual(len({row["Sample ID"] for row in rows}), 450)
        self.assertEqual(
            sum(bool(row[k].strip()) for row in rows for k in ("Image 1", "Image 2", "Image 3")),
            1350,
        )
        by_id = {row["Sample ID"]: row for row in rows}
        expected = {
            "P015": ("1 L Coca-Cola bottle (no label)", "Bottle"),
            "P293": ("1.5 L Coca-Cola bottle (no label)", "Bottle"),
            "P404": ("Flexible wrapper (user-verified)", "Wrapper / Flexible Packaging"),
            "P405": ("Bottle (user-verified)", "Bottle"),
        }
        for sample_id, (item, category) in expected.items():
            self.assertEqual(by_id[sample_id]["Item Type"], item)
            self.assertEqual(by_id[sample_id]["Final Waste Category"], category)

    def test_external_manifest(self):
        rows = read_csv(ROOT / "data/external_datasets/public_dataset_manifest.csv")
        self.assertEqual(len(rows), 4882)
        self.assertEqual(len({row["sha256"] for row in rows}), 4882)
        self.assertTrue(all(not row["source_relative_path"].startswith("/") for row in rows))
        self.assertEqual(sum(row["split"] == "test" for row in rows), 30)

    def test_experimental_model_is_separate_eight_class_model(self):
        path = ROOT / "models/experimental/item_form_mobilenetv2_baseline/model.keras"
        self.assertEqual(output_units(path), 8)

if __name__ == "__main__":
    unittest.main()
