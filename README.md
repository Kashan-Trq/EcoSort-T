# EcoSort

**Low-Cost RGB-Based Deep Learning for Visual Screening of Plastic Resin Categories**

EcoSort is a computer-vision research project investigating whether ordinary RGB images and computationally efficient deep-learning models can support preliminary visual screening of common plastic resin categories. The current deployed prototype uses an EfficientNetB0 image classifier and a Streamlit interface.

The research focus is the reliability of image-based screening, especially the effects of dataset provenance, class imbalance, image conditions, cross-dataset generalization and computational requirements. The project does **not** claim that an RGB image can chemically identify a polymer.

## Research topic

**Low-Cost RGB-Based Deep Learning for Visual Screening of Plastic Resin Categories: Evaluating Cross-Dataset Generalization and Computational Efficiency**

## Research question

To what extent can RGB-image-based deep-learning models distinguish PET, HDPE, PVC, LDPE, PP and PS across independent image datasets and varied imaging conditions, and what computational resources are required for practical deployment?

This is the research direction. Cross-dataset generalization and deployment-cost evaluation remain to be tested; they are not established findings of the current prototype.

## Project origin

The project developed from an earlier working model of plastic pyrolysis presented while representing my school at Lahore Science Mela. That work raised an upstream question: before plastic waste is sent for recycling or another recovery route, how can mixed plastic items be characterized in a practical and accessible way? EcoSort explores RGB computer vision as a possible first-stage screening approach.

## Current implementation

- **Application:** Streamlit web application.
- **Model:** EfficientNetB0 with ImageNet transfer learning.
- **Input:** 224 × 224 RGB images.
- **Output classes:** PET, HDPE, PVC, LDPE, PP and PS.
- **Training sources:** Roboflow Plastic Sorting Algorithm v1 and Roboflow Recy Clear Plastic Waste Type v1.
- **Local samples:** A separate collection of 450 physical waste items labelled by visible item form. These samples are not used as polymer ground truth in the resin classifier.

The active application is in [`app/`](app/). Its model and metadata files are in [`app/artifacts/`](app/artifacts/). A concise academic-facing summary is available as [`docs/PROJECT_SUMMARY.pdf`](docs/PROJECT_SUMMARY.pdf) and [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md).

## Current evidence — interpret cautiously

The supplied model metadata reports the following source-provided test result:

| Metric | Recorded result |
|---|---:|
| Test images | 30 |
| Accuracy | 86.67% |
| Macro-F1 | 0.8794 |
| Selected model stage | Fine-tuned EfficientNetB0 |

The 30 test images come from the source-provided test split of the Recy Clear dataset. The same dataset also contributes training and validation images. The source datasets do not provide common physical-item identifiers, so this is an **image-level** evaluation, not a verified physical-object-level split. The result is preliminary and must not be presented as real-world field accuracy or as proof of cross-dataset generalization.

A separate eight-class MobileNetV2 experiment was run on the local visible-item-form task. Its recorded test performance was poor (17.41% image-level accuracy and 13.43% sample-level accuracy). It is retained as an exploratory baseline, not as the active resin classifier. See [`docs/EXPERIMENTAL_ITEM_FORM_BASELINE.md`](docs/EXPERIMENTAL_ITEM_FORM_BASELINE.md).

## The two data components must remain separate

1. **External resin image datasets:** used for the six-class polymer visual-screening model.
2. **Local physical sample collection:** 450 sample records, eight visible item-form categories, and three image references per record. These labels describe object form, not verified polymer chemistry.

The corrected local manifest is [`data/local_collection/sample_manifest.csv`](data/local_collection/sample_manifest.csv). The raw manifest as received is retained separately for provenance. The image files themselves are not included in this repository package; only their manifest references are present.

## Run the application

Python 3.10 or 3.11 is recommended for the supplied TensorFlow/Streamlit environment.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The application expects these files in `app/artifacts/`:

- `ecosort_resin_classifier.keras`
- `class_names.json`
- `decision_threshold.json`
- `model_metadata.json`

## Reproduce resin-model training

The training notebook is [`experiments/notebooks/01_train_resin_classifier.ipynb`](experiments/notebooks/01_train_resin_classifier.ipynb). It downloads the two recorded Roboflow dataset versions using the Roboflow Python package. The API key is requested interactively with `getpass`; no API key is stored in this repository.

Install the research dependencies:

```bash
pip install -r experiments/requirements.txt
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the full procedure and caveats.

## Repository map

```text
app/                 Active Streamlit application and deployed model artifacts
data/                Dataset manifests, provenance and local sample documentation
docs/                Research framing, methods, model card and limitations
experiments/         Resin-model training notebook and research dependencies
models/experimental/ Separate eight-class local item-form baseline model
results/             Supplied metrics, reports and figures
scripts/             Manifest audit and project validation utilities
tests/               Repository consistency tests
```

## Important limitations

- RGB appearance is not chemical analysis.
- The public test set contains only 30 images.
- Public-source physical-item identifiers are unavailable.
- The local 450-sample images are not included in this package.
- The local sample weight field does not preserve separate measured and AI-estimated inputs or the averaging formula.
- The local item-form MobileNetV2 baseline performed poorly.
- Hardware cost, inference latency and energy use have not yet been benchmarked systematically.
- No recycling-versus-pyrolysis decision engine is implemented in the current application.

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) before interpreting any result.

## Data and licensing

The two Roboflow source pages identify their datasets as CC BY 4.0. Dataset attribution and source URLs are recorded in [`data/external_datasets/dataset_sources.csv`](data/external_datasets/dataset_sources.csv). Review the source terms and provide attribution when redistributing or adapting those datasets.

No open-source licence has been selected for EcoSort's own source code or model weights. See [`docs/LICENSING.md`](docs/LICENSING.md).

## Validation

Run the repository consistency checks:

```bash
python scripts/validate_project.py
python -m unittest discover -s tests -v
```

## Project links

- Live prototype: https://ecosort-pak.streamlit.app
- GitHub repository: https://github.com/Kashan-Trq/EcoSort-T
