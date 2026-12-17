# Dataset Provenance

## External resin image datasets

The current six-class EfficientNetB0 model was trained using the following versioned sources.

| Dataset | Publisher/workspace | Version | Role in saved pipeline |
|---|---|---:|---|
| Plastic Sorting Algorithm | Recyclable Sorting Algorithm | 1 | Train and validation |
| Recy Clear Plastic Waste Type | Recy Clear | 1 | Train, validation and test |

Source links and licensing notes are recorded in `data/external_datasets/dataset_sources.csv`.

### Saved manifest snapshot

The supplied public dataset manifest contains 4,882 retained image records after exact-file hash deduplication:

| Source | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Plastic Sorting Algorithm v1 | 3,978 | 120 | 0 | 4,098 |
| Recy Clear Plastic Waste Type v1 | 724 | 30 | 30 | 784 |
| **Total** | **4,702** | **150** | **30** | **4,882** |

The saved manifest contains 4,882 unique SHA-256 hashes. This establishes that no exact duplicate file hashes remain in that manifest; it does not establish that different images depict different physical objects.

### Combined class counts

| Resin class | Images |
|---|---:|
| HDPE | 1,408 |
| LDPE | 956 |
| PET | 1,068 |
| PP | 1,128 |
| PS | 236 |
| PVC | 86 |
| **Total** | **4,882** |

The distribution is imbalanced, especially for PS and PVC. The test set contains only 30 images.

### Licensing and attribution

The two official Roboflow Universe source pages identify the datasets as CC BY 4.0. Attribution is required under that licence. Check the source page and exact dataset-version terms again before redistribution or derivative use. The image files are not included in this repository; only a manifest with source-relative paths and hashes is included.

## Local physical sample collection

The separate local collection contains 450 sample records, three image references per record (1,350 references), and eight visible item-form categories. It is not a six-class polymer dataset. The actual local image files are not included in this repository package.

The corrected manifest and correction history are in `data/local_collection/`. The original manifest as received is preserved for provenance, but the corrected `sample_manifest.csv` is the canonical version for this release.
