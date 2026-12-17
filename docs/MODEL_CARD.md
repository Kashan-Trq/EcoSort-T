# Model Card: EcoSort EfficientNetB0 Resin Visual-Screening Model

## Model identity

- Name: EcoSort EfficientNetB0 resin visual screening model
- Architecture: EfficientNetB0 with ImageNet transfer learning
- Framework: TensorFlow/Keras
- Input: 224 × 224 RGB image
- Output: six-class softmax scores
- Selected training stage: fine-tuned
- Artifact: `app/artifacts/ecosort_resin_classifier.keras`

## Intended use

The model is a research prototype for preliminary visual screening of images into six resin-related classes. It can be used to explore the feasibility and limitations of RGB-based plastic-waste characterization.

## Out-of-scope use

The model must not be used as:
- chemical verification of polymer identity;
- a replacement for FTIR, NIR or other material-characterization methods;
- the sole basis for recycling, pyrolysis or disposal decisions;
- evidence of industrial or field-ready sorting performance.

## Output classes

PET, HDPE, PVC, LDPE, PP and PS.

## Training data

The saved metadata identifies two Roboflow datasets: Plastic Sorting Algorithm v1 and Recy Clear Plastic Waste Type v1. The local 450-sample item-form collection was not used as weak-label training data (`local_weak_labels_used` is false).

The saved public manifest contains 4,882 image records. The 30-image test set is a source-provided image-level split from the Recy Clear dataset; that source also contributes training and validation images.

## Recorded evaluation

| Metric | Value |
|---|---:|
| Test images | 30 |
| Accuracy | 0.8667 |
| Macro-F1 | 0.8794 |

These are preliminary image-level results. Physical-item identifiers are unavailable in the public sources. The result does not establish object-level independence, external-dataset generalization or field accuracy.

## Confidence and threshold handling

The deployed application uses a score threshold of approximately 0.625 and a top-two margin threshold of 0.10. The saved warning states that softmax scores are not calibrated probabilities of chemical polymer identity.

## Known limitations

- Small test set (30 images).
- Imbalanced class distribution, particularly PS and PVC.
- No common physical-item identifiers in source datasets.
- RGB appearance is not a direct measurement of polymer chemistry.
- Generalization to new cameras, waste streams and capture conditions has not been established.
- Computational cost and energy use have not yet been benchmarked systematically.
