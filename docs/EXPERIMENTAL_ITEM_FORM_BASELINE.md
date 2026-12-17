# Exploratory Eight-Class Item-Form Baseline

## Purpose

A separate MobileNetV2 model was trained for an eight-class local item-form task. This task is distinct from the six-class EfficientNetB0 resin visual-screening model used by the Streamlit application.

## Labels

Bag / Film; Bottle; Cap / Lid; Container / Tray; Cup; Rigid Part / Fragment; Straw / Utensil; Wrapper / Flexible Packaging.

These labels describe visible item form, not verified polymer chemistry.

## Recorded baseline results

| Evaluation unit | Accuracy | Macro-F1 | Support |
|---|---:|---:|---:|
| Image-level | 0.1741 | 0.1023 | 201 images |
| Sample-level | 0.1343 | 0.0540 | 67 samples |

The results indicate poor performance. This model should not be presented as a successful classifier or used as evidence that the local dataset is ready for deployment.

## Included artifacts

- `models/experimental/item_form_mobilenetv2_baseline/model.keras`
- `models/experimental/item_form_mobilenetv2_baseline/class_names.json`
- `results/local_item_form_baseline/metrics.txt`
- Image-level and sample-level classification reports
- Image-level and sample-level confusion matrices
- Training-loss figure

## Reproducibility status

The uploaded project archive did not contain the training notebook or script for this MobileNetV2 baseline. Its weights and reported results are retained for transparency, but the full training procedure cannot be reconstructed from the supplied files alone. Do not infer missing hyperparameters or training settings.

## Interpretation

The low metrics suggest that the current eight-class task, its labels, the data, the model or their combination need further investigation. A future experiment should first audit label quality, inspect class overlap, verify sample-level splits, and compare a simple non-neural baseline before retraining.
