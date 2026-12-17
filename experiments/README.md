# Experiments

The current reproducible training workflow is in `notebooks/01_train_resin_classifier.ipynb`. It trains the six-class EfficientNetB0 resin visual-screening model from the two version-1 Roboflow datasets.

The local 450-sample visible-item-form collection is deliberately excluded from resin training. The separate MobileNetV2 item-form baseline is retained under `models/experimental/` and its poor results are documented under `results/local_item_form_baseline/`.

Install research dependencies with:

```bash
pip install -r experiments/requirements.txt
```

The notebook prompts for a Roboflow API key at runtime and does not store credentials.
