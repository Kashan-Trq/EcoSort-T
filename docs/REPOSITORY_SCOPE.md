# Repository Scope and File Selection

This repository release contains the current six-class RGB resin visual-screening application, its matching EfficientNetB0 artifact, the supplied resin training notebook, dataset manifests and results.

The following supplied files were not copied into the active release:
- Older Streamlit app variants, because the later header-fixed version is the selected active entry point.
- Duplicate copies of the same EfficientNetB0 artifact.
- Intermediate EfficientNetB0 checkpoints (`head_best.keras` and `fine_tune_best.keras`), because the deployed model is already included and the notebook can regenerate checkpoints.
- Older audit CSVs and the old audit report, because their P015/P293/P404/P405 findings predate the user's later physical review and cross-verification.
- The earlier planning PDF describing an unimplemented recycling/pyrolysis decision engine.
- Raw local photographs, because they were not present in the uploaded ZIP.

The source manifest as received is preserved in `data/local_collection/source_manifest_as_received.csv`. The corrected manifest is the canonical file for this release.
