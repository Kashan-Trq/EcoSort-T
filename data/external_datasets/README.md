# External Resin Datasets

The CSV manifest contains 4,882 image records retained by the supplied training pipeline after exact SHA-256 deduplication. The image files are not included. Paths are source-relative, not absolute Colab paths.

Sources:
1. Roboflow Plastic Sorting Algorithm v1.
2. Roboflow Recy Clear Plastic Waste Type v1.

The training notebook records both datasets as CC BY 4.0. The official Roboflow Universe pages also display CC BY 4.0. See `dataset_sources.csv` for attribution and links.

The manifest class distribution is imbalanced. The test split contains 30 images only, all from the Recy Clear source's test partition. The Recy Clear source also contributes training and validation images. This is not a wholly unseen-source evaluation.
