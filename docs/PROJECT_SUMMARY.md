# EcoSort — Project Summary

## Research topic

**Low-Cost RGB-Based Deep Learning for Visual Screening of Plastic Resin Categories: Evaluating Cross-Dataset Generalization and Computational Efficiency**

## Research question

To what extent can RGB-image-based deep-learning models distinguish PET, HDPE, PVC, LDPE, PP and PS across independent image datasets and varied imaging conditions, and what computational resources are required for practical deployment?

## Background

EcoSort developed from an earlier working model of plastic pyrolysis presented while representing my school at Lahore Science Mela. The project grew from a question that precedes waste recovery: how can mixed plastic items be characterized before a recycling or treatment route is considered? EcoSort investigates whether ordinary RGB images and computer-vision models can provide a useful first-stage visual screening method where specialized sorting equipment may be difficult to access.

## Current implementation

A Streamlit application has been developed around an EfficientNetB0 image classifier using ImageNet transfer learning. The model accepts 224 × 224 RGB images and returns a visual estimate among six resin classes: PET, HDPE, PVC, LDPE, PP and PS. The saved model metadata identifies two training sources: Roboflow Plastic Sorting Algorithm v1 and Roboflow Recy Clear Plastic Waste Type v1.

## Preliminary model result

The supplied metadata reports 86.67% accuracy and a macro-F1 score of 0.8794 on 30 test images. These images belong to a source-provided image-level test split from the Recy Clear dataset. The same dataset also contributes training and validation images, and physical-item identifiers are not available. The result is therefore preliminary and does not establish field accuracy, physical-item-level independence or generalization to a wholly unseen dataset.

## Local sample collection

A separate collection contains 450 physical waste sample records, each with three image references, organized into eight visible item-form categories. It is not a verified six-polymer dataset and has not been used as polymer ground truth by the current resin model. Four item descriptions/categories were corrected following the project owner's physical review and cross-verification; the correction log is included in `data/local_collection/`.

The raw image files are not included in this repository package. The local manifest contains their original path references.

## Research direction

The next research stage is to test the classifier on genuinely independent image sources, evaluate robustness under different lighting, backgrounds, camera conditions and object states, and measure inference latency, memory use and hardware cost. These experiments are necessary before claiming that the approach is low-cost in practice or generalizes beyond its current source data.

## Scope boundary

The current application provides visual screening estimates only. It does not chemically verify polymer identity, determine recyclability, or implement a validated recycling-versus-pyrolysis decision framework.
