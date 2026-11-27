# Honey bee disease dataset audit

Code, per-image file lists and model predictions for the paper *Is 99% Real? Source Shortcuts, Leakage and Label Errors in a Web-Collected Honey Bee Disease Image Dataset* (submitted to ICIP 2027).

The paper audits a five-class honey bee disease dataset of 9,153 web-collected images on which EfficientNetV2-S reaches 99.1% accuracy with a random split. The audit finds three problems. Image sources leave fingerprints that predict the class. 34.4% of the cleaned images are augmented copies made before splitting. And 98.4% of the *External Parasite* originals are frames of VarroaDataset, whose own annotation labels 67.8% of them healthy.

## What is and is not included

The images are not included. Many of the web images are copyrighted. The two public datasets should be downloaded from their own pages:

| Dataset | Where | File the scripts need |
|---|---|---|
| VarroaDataset (Schurischuster and Kampel, CC BY 4.0) | Zenodo, doi:10.5281/zenodo.4085044 | the ground-truth file `gt.csv` |
| BeeImage (J. Yang) | Kaggle, `jenny18/honey-bee-annotated-images` | `bee_data.csv` |

Per-image URLs of the web images were not recorded, so the web part of the dataset cannot be downloaded again. `data/file_list.csv` gives the name, size, MD5 and difference hash of every processed image, so a copy can be checked against it.

The following steps run **without images**:
- `check_numbers.py`
- `rescoring.py`
- `table_benchmark.py`
- `mcnemar_by_source.py`
- `reproduce_group_folds.py`

The preprocessing pipeline, the probes, the augmented-copy matching and Fig. 1 need the images.

## Layout

```
pipeline/    preprocessing and training scripts (written for Google Colab)
analysis/    audit and evaluation scripts used for the paper
data/        per-image tables (no images)
results/     out-of-fold predictions, training log, analysis outputs
figures/     Fig. 1 and Fig. 3 of the paper
```

### data/

All tables identify an image by `path` = `<class folder>/<file name>` or by `cls` and `file`.

| File | Rows | Content |
|---|---|---|
| `file_list.csv` | 8,881 | every processed image: class, `aug` flag, size in bytes, MD5, 64-bit dHash |
| `provenance.csv` | 8,881 | source of each image (VarroaDataset, BeeImage or web); for VarroaDataset frames the split, video, label (0, 1, 3) and number of boxes; for BeeImage frames the health label, location, date and session |
| `groups.csv` | 5,824 | source group of each original used for group CV (3 VarroaDataset videos, 6 BeeImage sessions, 20 web clusters, 1 singleton) |
| `group_folds.csv` | 5,824 | the exact group-CV fold of each original (see the note on scikit-learn below) |
| `aug_matches.csv` | 3,057 | best-matching original for each `aug_*` copy (ORB keypoints + RANSAC); 30 or more inliers counts as a match |

Hashes are of the processed images (384×384, gray padding, background removed, JPEG quality 90), not of the original downloads.

### results/

| File | Content |
|---|---|
| `oof/oof_*.csv` | out-of-fold predictions (`path, true, pred`) for all six configurations, 5,824 rows each |
| `final_experiments_log.txt` | training log of `pipeline/final_experiments.py` |
| `table_benchmark.csv` | Table IV |
| `rescoring.json` | Table III rows (d), (e) and the re-scoring against the VarroaDataset annotation, camera test, confidence intervals |
| `mcnemar_effnet_vs_swin.txt` | McNemar comparison of EfficientNetV2-S and Swin-T, by source |
| `probes.json` | Table II, debiased columns |
| `check_numbers.md` | 89 numbers from the paper recomputed from the files above; all match |

## Reproducing the numbers

Use Python 3.11 or newer (tested with 3.13) and the analysis requirements:

```
pip install -r requirements.txt
```

Recompute and check all data-derived numbers in the paper:

```
python analysis/check_numbers.py path/to/gt.csv path/to/bee_data.csv
```

Run individual steps:

```
python analysis/reproduce_group_folds.py data/groups.csv results/final_experiments_log.txt data/group_folds.csv
python analysis/table_benchmark.py results/table_benchmark.csv results/oof/oof_effnet_ce.csv:effnet_ce results/oof/oof_swin_t_ce.csv:swin_t_ce
python analysis/rescoring.py data/provenance.csv results/rescoring.json results/oof/oof_effnet_ce_random.csv:effnet_random results/oof/oof_effnet_ce.csv:effnet_group results/oof/oof_swin_t_ce.csv:swin_group
python analysis/mcnemar_by_source.py data/provenance.csv results/oof/oof_effnet_ce.csv results/oof/oof_swin_t_ce.csv
```

These steps need the processed images:

```
python analysis/provenance.py <images> path/to/gt.csv path/to/bee_data.csv data/provenance.csv
python analysis/probes.py <images> data/groups.csv data/provenance.csv results/probes.json
python analysis/aug_match.py <images> data/aug_matches.csv
python analysis/aug_affine.py <images> data/aug_matches.csv
python analysis/make_figures.py <images> data/provenance.csv results/rescoring.json figures
python analysis/make_file_list.py <images> data/file_list.csv
```

`<images>` is the processed dataset: one folder per class, as written by `pipeline/debias_pipeline.py`.

## Where each result comes from

| Paper | Script | Output |
|---|---|---|
| Table I, cleaning counts | `pipeline/debias_pipeline.py` | console output |
| Table I, provenance | `analysis/provenance.py` | `data/provenance.csv` |
| Duplicate and near-duplicate counts | `pipeline/dataset_integrity_check.py` | console output |
| Augmented copies | `analysis/aug_match.py`, `analysis/aug_affine.py` | `data/aug_matches.csv` |
| Table II, raw column | `pipeline/shortcut_breakdown.py` (raw images) | console output |
| Table II, debiased columns | `analysis/probes.py` | `results/probes.json` |
| Table III (a) | `pipeline/phase0_hypothesis_check.py` | console output |
| Table III (b), (c) | `pipeline/honest_eval.py` | console output |
| Table III (d), (e), primed rows; Fig. 3 | `pipeline/final_experiments.py`, `analysis/rescoring.py` | `results/oof/`, `results/rescoring.json` |
| Table IV, McNemar test | `analysis/table_benchmark.py`, `analysis/mcnemar_by_source.py` | `results/table_benchmark.csv`, `results/mcnemar_effnet_vs_swin.txt` |
| Fig. 1, Fig. 3 | `analysis/make_figures.py` | `figures/` |

The runs behind Table III rows (a) to (c) did not save per-image predictions, so only their scripts are included.

## Notes

**Group folds and scikit-learn versions.** Training ran with scikit-learn older than 1.8. In those versions `StratifiedGroupKFold(shuffle=True)` shuffles the class counts of the groups but not the groups themselves, which was fixed in 1.8. The two versions therefore give different folds for the same seed. `analysis/reproduce_group_folds.py` implements both. The old behavior reproduces every fold in the training log, and the per-fold accuracies in the log can be recomputed from the out-of-fold files with these folds. In that split one fold holds all three VarroaDataset videos for testing. To retrain on the same folds with a current scikit-learn, read them from `data/group_folds.csv` instead of recomputing them. `analysis/probes.py` was run with scikit-learn 1.9.1.

**Pipeline scripts.** The scripts in `pipeline/` were written for Google Colab. Edit the paths at the top of each script before running it. Some comments are in Bengali.

**VarroaDataset labels.** The ground-truth file uses labels 0, 1 and 3. Frames labeled 1 or 3 have one to three boxes and frames labeled 0 have none. Labels 1 and 3 together match the published number of infected samples (3,947), so we treat both as infested.

## License

The code is under the MIT License. VarroaDataset metadata in `data/provenance.csv` and the images in Fig. 1 come from VarroaDataset (Schurischuster and Kampel, CC BY 4.0); the background was removed in Fig. 1. BeeImage metadata is subject to the terms of its Kaggle page.

## Citation

A citation will be added after publication.
