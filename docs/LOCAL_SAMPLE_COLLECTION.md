# Local Physical Sample Collection

## Overview

The local collection contains 450 physical sample records. Each record has three image-path references in the manifest, for 1,350 expected photograph references in total. The eight labels describe visible item form:

1. Bag / Film
2. Bottle
3. Cap / Lid
4. Container / Tray
5. Cup
6. Rigid Part / Fragment
7. Straw / Utensil
8. Wrapper / Flexible Packaging

These are object-form categories, not polymer-resin labels. A bottle, for example, may be made from more than one polymer type. The local collection must not be merged into the six-class resin training dataset as verified polymer ground truth.

## Canonical files

- `data/local_collection/sample_manifest.csv` — corrected canonical manifest for this release.
- `data/local_collection/source_manifest_as_received.csv` — unmodified manifest supplied in the project archive.
- `data/local_collection/correction_log.csv` — four user-confirmed item/category corrections.
- `data/local_collection/item_form_classes.json` — eight visible-form labels.
- `category_distribution.csv` and `split_distribution.csv` — summaries computed from the corrected manifest.

## User-confirmed corrections

- P015: 1 L Coca-Cola bottle without a label; category Bottle.
- P293: 1.5 L Coca-Cola bottle without a label; category Bottle.
- P404: flexible wrapper; category Wrapper / Flexible Packaging.
- P405: bottle; category Bottle.

The P015 and P293 records are retained as two distinct physical samples based on the user's physical review. The previous P404/P405 identical-image flag was reviewed by the user; the image was not counted as an additional sample. The 14 previously alleged extra files were cross-checked by the user and are not counted as additional samples.

The uploaded project archive for this repository build does not contain the raw local photographs. These corrections are therefore recorded from the user's prior physical review and cross-verification; this build does not claim to have re-opened the original photo files.

## Splits

The corrected manifest contains 315 training, 68 validation and 67 test sample records. When training or evaluating on the local images, all views of a physical sample must remain in the same split. The supplied baseline reports 67 test samples and 201 test images.

## Weight field

The manifest contains one field, `Weight (g)`. The project owner has explained that the source label `Auto-assigned` refers to an AI-assisted average of measured and estimated weights. However, this export does not contain the separate measured value, the separate AI-estimated value or the averaging formula. The recorded value cannot therefore be independently recalculated from this file. Preserve it as a recorded value with unresolved calculation provenance; do not describe it as a verified direct measurement.

## Image availability

The repository package includes the manifest references but not the 1,350 image files. The 14 previously alleged extra files are not counted as additional samples based on the user's cross-check. Do not infer the presence of image files from the manifest paths alone.
