# Current Model Methodology

This document describes the pipeline recorded in the supplied training notebook and model metadata. It distinguishes implemented steps from additional experiments that remain necessary.

## 1. External image sources

The six-class resin model uses two Roboflow classification datasets, both downloaded at version 1:

- Roboflow Plastic Sorting Algorithm v1
- Roboflow Recy Clear Plastic Waste Type v1

The notebook normalizes source class-folder names into PET, HDPE, PVC, LDPE, PP and PS. Unrecognized/other labels are not forced into one of these six classes.

## 2. Image integrity and duplicate handling

The training notebook verifies that each image can be opened and computes a SHA-256 hash. Exact duplicate files with consistent labels are reduced to one record, with the source split priority ordered as test, validation, then train. Exact duplicate hashes with conflicting labels are excluded.

The saved manifest contains 4,882 rows and 4,882 unique SHA-256 values. Exact-file hashing cannot detect different photographs of the same physical object. The public sources do not provide a common physical-item identifier, so the resulting partitions cannot be described as physical-object-grouped.

## 3. Dataset split

The saved manifest contains:

| Split | Images |
|---|---:|
| Train | 4,702 |
| Validation | 150 |
| Test | 30 |
| Total | 4,882 |

The 30 test images come from the source-provided test split of Roboflow Recy Clear Plastic Waste Type v1. Training also includes images from that source's training split. This is a held-out image split within the combined source data, not a test on a completely unseen external dataset.

## 4. Preprocessing

- Input image size: 224 × 224 pixels.
- Input channels: RGB.
- Batch size: 24.
- Random seed: 42.
- TensorFlow image resizing is used in the training pipeline.
- Training augmentation includes horizontal flipping, small rotations, zoom and contrast variation.
- Class weights are calculated from the training labels.

## 5. Model architecture and training

The recorded model is EfficientNetB0 initialized with ImageNet weights. The classifier head consists of global average pooling, dropout (0.35) and a six-unit softmax output layer.

### Stage A — classifier head

- Backbone frozen.
- Adam optimizer, learning rate 1e-3.
- Sparse categorical cross-entropy with label smoothing 0.04.
- Maximum 15 epochs.
- Early stopping on validation loss (patience 4).
- Reduce learning rate on plateau (factor 0.4; patience 2).

### Stage B — fine-tuning

- The final 35 backbone layers are made trainable.
- Batch-normalization layers remain frozen.
- Adam optimizer, learning rate 1e-5.
- Sparse categorical cross-entropy with label smoothing 0.02.
- Maximum 8 epochs.
- Early stopping on validation loss (patience 3).
- The selected stage is determined using validation macro-F1.

The saved model metadata records `fine_tuned` as the selected stage.

## 6. Threshold and review logic

The saved decision threshold is approximately 0.625, with a top-two score margin threshold of 0.10. The threshold was selected using validation predictions according to the rule recorded in the notebook. Softmax scores are not calibrated probabilities of chemical polymer identity.

## 7. Evaluation

The saved test metrics are:

- Test images: 30
- Accuracy: 0.8667
- Macro-F1: 0.8794

The result is limited by the small test set, image-level split, lack of physical-item identifiers and the fact that the test images come from a dataset also represented in training. No real-world field accuracy claim is justified.

## 8. Local samples

The 450-sample local collection is excluded from this resin training pipeline. Its labels describe visible item form rather than verified polymer identity. The notebook explicitly keeps local weak labels disabled (`local_weak_labels_used: false` in the saved metadata).

## 9. Experiments still required

- Evaluation on a dataset source not used during training or model selection.
- Physical-object-level grouping where identifiers can be obtained.
- Robustness testing across cameras, lighting, backgrounds and contamination.
- Model comparison under identical splits and preprocessing.
- Hardware benchmarking for latency, memory, energy and cost.
