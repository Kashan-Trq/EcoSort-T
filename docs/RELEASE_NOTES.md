# Repository Release Notes

## Initial research-oriented repository build

This release organizes the supplied project files into an academic-facing repository and separates the resin visual-screening model from the local item-form baseline.

### Canonical application

`Prototype/streamlit_app_header_fixed.py` was selected as the active application because it contains the later header-spacing correction. Earlier app variants were not copied into the active deployment path to avoid ambiguity.

### Canonical resin model

The deployed EfficientNetB0 model and its matching class names, threshold and metadata were copied into `app/artifacts/`. The model file in `Prototype/` was byte-identical to the matching exported artifact under `EcoSort_Resin_Model_Output/artifacts/`; only one canonical copy is included.

### Local sample corrections

The canonical local manifest includes user-confirmed corrections for P015, P293, P404 and P405. The original manifest as supplied is preserved separately. The older audit CSVs and audit report were not copied because they contain pre-correction findings that conflict with the user's later physical review and cross-verification.

The 14 previously alleged extra image files are not counted as additional sample records, based on the user's cross-check. The uploaded archive did not contain the raw photographs, so this repository build does not claim to have repeated a byte-level image audit.

### Superseded planning document

An earlier planning PDF described a proposed recycling/pyrolysis decision framework and a 45–54 day development plan. That decision engine is not implemented in the current application and was therefore not included as active project documentation. The current research topic is RGB-based visual screening of six resin categories.
