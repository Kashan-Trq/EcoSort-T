# Limitations and Responsible Interpretation

1. **Visual appearance is not chemical identity.** RGB images do not directly measure polymer composition. Similar-looking resins, multilayer packaging, additives and contamination can mislead a classifier.
2. **Small resin test set.** The saved test result is based on 30 images.
3. **Image-level split.** Public source datasets do not provide a shared physical-item identifier. The saved test split cannot establish object-level independence.
4. **Not an unseen-source test.** The Recy Clear dataset contributes training, validation and test images. The existing result is not evidence of generalization to a wholly unseen source.
5. **Class imbalance.** The saved public manifest has 86 PVC images and 236 PS images, compared with more than 1,000 images in several other classes.
6. **Uncalibrated scores.** Softmax scores are not calibrated probabilities of chemical identity.
7. **Local labels are item-form labels.** The 450-sample collection is not verified polymer ground truth and is kept separate from resin training.
8. **Weight provenance is incomplete.** The local manifest does not preserve separate measured and AI-estimated values or the formula used to calculate the recorded average.
9. **Local images are not in this release package.** The sample manifest contains image-path references, not the photographs themselves.
10. **Poor local baseline.** The exploratory eight-class MobileNetV2 model has low image-level and sample-level performance.
11. **Low-cost has not been demonstrated.** Hardware, energy, latency and total deployment costs still need measurement.
12. **No treatment decision engine.** The current application does not implement a validated recycling-versus-pyrolysis decision system.
13. **No laboratory material verification.** The supplied files do not include FTIR, NIR or other independent chemical verification for the local sample labels.

The prototype is intended for research and demonstration. Its output should not independently authorize recycling, pyrolysis or disposal decisions.
