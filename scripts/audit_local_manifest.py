#!/usr/bin/env python3
"""Audit the local sample manifest without claiming to inspect image files."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "local_collection" / "sample_manifest.csv"
OUTPUT = ROOT / "results" / "local_collection_manifest_audit.json"

REQUIRED = [
    "Sample ID", "Item Type", "Final Waste Category", "Weight (g)", "ML Split",
    "Batch Folder", "Image 1", "Image 2", "Image 3", "Label Provenance",
]

def main() -> int:
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames or []

    missing_columns = [name for name in REQUIRED if name not in columns]
    if missing_columns:
        raise SystemExit(f"Missing required columns: {missing_columns}")

    sample_ids = [row["Sample ID"].strip() for row in rows]
    categories = Counter(row["Final Waste Category"].strip() for row in rows)
    splits = Counter(row["ML Split"].strip() for row in rows)
    image_references = sum(
        bool(row[field].strip())
        for row in rows
        for field in ("Image 1", "Image 2", "Image 3")
    )
    duplicate_ids = sorted(
        sample_id for sample_id, count in Counter(sample_ids).items() if count > 1
    )

    summary = {
        "manifest_path": "data/local_collection/sample_manifest.csv",
        "records": len(rows),
        "unique_sample_ids": len(set(sample_ids)),
        "duplicate_sample_ids": duplicate_ids,
        "image_references_present": image_references,
        "category_counts": dict(sorted(categories.items())),
        "split_counts": dict(sorted(splits.items())),
        "photo_files_present_in_repository": False,
        "scope_note": (
            "This script audits manifest structure only. It does not open or verify the "
            "photographs referenced by the manifest."
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if len(rows) != 450 or len(set(sample_ids)) != 450 or image_references != 1350:
        return 1
    if duplicate_ids:
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
