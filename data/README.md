# Data Directory

This directory contains dataset manifests and provenance records, not the full image datasets.

- `external_datasets/` — manifest and provenance for the two Roboflow resin-classification sources used by the EfficientNetB0 model.
- `local_collection/` — corrected manifest for 450 locally collected physical samples, categorized by visible item form.

Do not combine the two data components as though they share the same label ontology. External data labels are resin classes; local labels are visible item-form categories.
