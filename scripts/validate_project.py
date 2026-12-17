#!/usr/bin/env python3
"""Run cross-file consistency checks for the EcoSort repository."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def keras_output_units(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
    units = []
    for layer in config.get("config", {}).get("layers", []):
        if layer.get("class_name") == "Dense":
            units.append(layer.get("config", {}).get("units"))
    if not units or not isinstance(units[-1], int):
        raise ValueError(f"Could not read final Dense output units from {path}")
    return units[-1]

def main() -> int:
    errors = []

    artifacts = ROOT / "app" / "artifacts"
    classes = json.loads((artifacts / "class_names.json").read_text(encoding="utf-8"))
    metadata = json.loads((artifacts / "model_metadata.json").read_text(encoding="utf-8"))
    threshold = json.loads((artifacts / "decision_threshold.json").read_text(encoding="utf-8"))
    model_path = artifacts / "ecosort_resin_classifier.keras"

    if classes != metadata.get("classes"):
        errors.append("App class_names.json does not match model_metadata.json classes.")
    if keras_output_units(model_path) != len(classes):
        errors.append("Resin model output dimension does not match class_names.json.")
    if abs(float(threshold.get("threshold", -1)) - 0.625) > 1e-6:
        errors.append("Decision threshold differs from the supplied model metadata.")
    if not (0 <= float(threshold.get("threshold", -1)) <= 1):
        errors.append("Decision threshold is outside [0, 1].")

    metrics = json.loads((ROOT / "results/resin_classifier/test_metrics.json").read_text(encoding="utf-8"))
    if metrics != metadata.get("test_metrics"):
        errors.append("Resin test_metrics.json does not match app model_metadata.json.")
    if metrics.get("test_images") != 30:
        errors.append("Expected 30 recorded resin test images.")
    if abs(float(metrics.get("accuracy", -1)) - 0.8666666666666667) > 1e-9:
        errors.append("Recorded resin accuracy is inconsistent.")
    if abs(float(metrics.get("macro_f1", -1)) - 0.8793752543752543) > 1e-9:
        errors.append("Recorded resin macro-F1 is inconsistent.")

    local = read_csv(ROOT / "data/local_collection/sample_manifest.csv")
    ids = [row["Sample ID"] for row in local]
    if len(local) != 450 or len(set(ids)) != 450:
        errors.append("Corrected local manifest must contain 450 unique sample IDs.")
    if sum(bool(row[k].strip()) for row in local for k in ("Image 1", "Image 2", "Image 3")) != 1350:
        errors.append("Corrected local manifest must contain 1,350 image references.")

    by_id = {row["Sample ID"]: row for row in local}
    expected = {
        "P015": ("1 L Coca-Cola bottle (no label)", "Bottle"),
        "P293": ("1.5 L Coca-Cola bottle (no label)", "Bottle"),
        "P404": ("Flexible wrapper (user-verified)", "Wrapper / Flexible Packaging"),
        "P405": ("Bottle (user-verified)", "Bottle"),
    }
    for sample_id, (item, category) in expected.items():
        row = by_id.get(sample_id)
        if row is None or row["Item Type"] != item or row["Final Waste Category"] != category:
            errors.append(f"User-confirmed correction mismatch for {sample_id}.")

    external = read_csv(ROOT / "data/external_datasets/public_dataset_manifest.csv")
    if len(external) != 4882:
        errors.append("External manifest must contain 4,882 retained image records.")
    if len({row["sha256"] for row in external}) != 4882:
        errors.append("External manifest SHA-256 values are not unique.")
    if any(row["source_relative_path"].startswith("/") for row in external):
        errors.append("External manifest contains an absolute path.")

    local_model = ROOT / "models/experimental/item_form_mobilenetv2_baseline/model.keras"
    if keras_output_units(local_model) != 8:
        errors.append("Local item-form baseline model should have eight output units.")

    app_source = (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
    compile(app_source, "app/streamlit_app.py", "exec")

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        return 1

    print("VALIDATION PASSED")
    print("- Six-class app metadata, threshold and model output agree.")
    print("- Resin test metrics agree across metadata and results.")
    print("- Local manifest has 450 unique samples and 1,350 image references.")
    print("- P015, P293, P404 and P405 corrections agree with the correction log.")
    print("- External manifest has 4,882 unique image hashes and portable paths.")
    print("- Experimental MobileNetV2 model has eight outputs.")
    print("- Active Streamlit application passes Python syntax compilation.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
