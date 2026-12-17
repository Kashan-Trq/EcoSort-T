# Local Sample Manifest

`sample_manifest.csv` is the corrected canonical manifest for 450 physical sample records. `source_manifest_as_received.csv` preserves the unmodified file supplied in the project archive.

The records have three image references each (1,350 references total) and are categorized into eight visible item-form classes. The actual photographs are not included in this repository package.

Four corrections are recorded in `correction_log.csv`:
- P015: 1 L Coca-Cola bottle without label — Bottle.
- P293: 1.5 L Coca-Cola bottle without label — Bottle.
- P404: flexible wrapper — Wrapper / Flexible Packaging.
- P405: bottle — Bottle.

The 14 previously alleged extra files were cross-checked by the user and are not counted as additional sample records. A previously flagged identical image between P404/P405 was reviewed and was not treated as an additional sample. The user-confirmed identities for P015 and P293 supersede the older automated duplicate flag.

The `Label Provenance` field contains `Auto-assigned` in the source export. The project owner explained that this refers to an AI-assisted average of measured and estimated weights. However, the export contains only one `Weight (g)` column and not the separate inputs or calculation formula. Treat those values as recorded values with unresolved calculation provenance.

These visible item-form labels are not polymer-resin labels and must not be used as verified PET/HDPE/PVC/LDPE/PP/PS ground truth.
