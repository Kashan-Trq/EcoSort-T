# Research Overview

## Working title

**Low-Cost RGB-Based Deep Learning for Visual Screening of Plastic Resin Categories: Evaluating Cross-Dataset Generalization and Computational Efficiency**

## Research question

To what extent can RGB-image-based deep-learning models distinguish PET, HDPE, PVC, LDPE, PP and PS across independent image datasets and varied imaging conditions, and what computational resources are required for practical deployment?

## Problem statement

Specialized plastic-sorting systems can use near-infrared or other material-sensing technologies. Such equipment may be difficult to obtain in settings with limited infrastructure. EcoSort investigates whether ordinary RGB images and computationally efficient neural networks can provide a useful preliminary visual-screening step.

The scientific challenge is that visible appearance is an imperfect proxy for polymer chemistry. Different polymers can look similar, and surface labels, contamination, color, shape, lighting and camera conditions can influence predictions. The model must therefore be evaluated for generalization and failure modes, not judged only by an image-level accuracy score from a small source-provided test split.

## Aim

To evaluate the reliability and computational requirements of RGB-based deep-learning models for preliminary visual screening of six common plastic resin categories.

## Objectives

1. Document the provenance and label definitions of the external resin image datasets.
2. Reconstruct the existing EfficientNetB0 training and evaluation pipeline.
3. Test the model on data from sources not used for training or model selection.
4. Evaluate performance under changes in lighting, background, orientation, resolution and surface condition.
5. Compare the existing model with computationally lighter architectures under a common evaluation protocol.
6. Measure model size, inference latency, memory use and hardware requirements.
7. Define when low-confidence or unfamiliar inputs should be referred for manual or instrumental verification.

## Current stage

The Streamlit prototype and six-class EfficientNetB0 model are available. The saved evaluation includes 30 image-level test cases. The research question is defined, but the central cross-dataset and deployment-efficiency experiments have not yet been completed.

## Scope boundaries

- The current model predicts one of six visual resin labels; it does not chemically verify material composition.
- The local 450-sample archive is labelled by visible item form and is separate from the resin classifier.
- No pyrolysis-suitability or recycling decision engine is implemented in the current application.
- "Low-cost" is a research objective to be measured, not a demonstrated result.
