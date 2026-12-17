# Reproducibility Guide

## Run the Streamlit prototype

Use Python 3.10 or 3.11 and create a virtual environment.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app loads the model and metadata from `app/artifacts/`. Keep the four artifact files together.

## Re-run the resin-model training notebook

1. Install dependencies from `experiments/requirements.txt`.
2. Open `experiments/notebooks/01_train_resin_classifier.ipynb` in Google Colab or a compatible Jupyter environment.
3. Set `PROJECT_DIR` in the notebook to the repository folder in Google Drive.
4. Run the notebook cells in order.
5. When prompted, enter a Roboflow API key through the hidden `getpass` prompt. Do not paste API keys into notebook source or commit them.
6. The notebook downloads the specified version-1 public datasets, builds a normalized manifest, verifies image readability, performs exact SHA-256 deduplication, trains the EfficientNetB0 model, evaluates the source-provided test split and exports the artifacts to `app/artifacts/`.

The notebook uses the source-provided train/validation/test partitions when available. It does not create physical-object groups because the public sources do not provide common item identifiers.

## Local data audit

Run:

```bash
python scripts/audit_local_manifest.py
```

This checks manifest structure, sample IDs, image references, visible-form category counts and split counts. It does not inspect photographs because the raw image files are not included in this release.

## Repository consistency checks

Run:

```bash
python scripts/validate_project.py
python -m unittest discover -s tests -v
```

These checks verify metadata, class lists, model output dimensions, dataset manifest counts and the user-confirmed local sample corrections. They do not validate model accuracy or chemical identity.
