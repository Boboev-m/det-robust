# Object-detector robustness to image corruptions (BDD100K, DAWN)

Code and result tables for the paper *Does Fine-Tuning on Road-Scene Data Make Object Detectors More Robust? An Empirical Study of Image Corruptions on BDD100K and DAWN*.

Detectors: YOLOv8n, RT-DETR-L (Ultralytics), Faster R-CNN, RetinaNet (torchvision), each zero-shot (COCO weights) and fine-tuned on BDD100K.
Corruptions: fog, rain, low light, motion blur, defocus blur, Gaussian noise, severities 1-5. Test set: 1,250 daytime BDD100K validation images; external check: DAWN (1,027 images).

## Data (not included)
Download from the original sources and follow their terms:
- BDD100K (images and labels): https://www.bdd100k.com/ (distributed under the BDD100K license, copyright The Regents of the University of California).
- DAWN: https://data.mendeley.com/datasets/766ygrbt8y (listed as CC BY-NC 3.0; commercial use/distribution prohibited).

Corrupted images are **not** distributed; regenerate them (deterministic: seeded from image name + corruption + severity).
Included instead: image-name lists (`data/`) and the final result tables (`results/`, `paper_outputs/`).

Expected layout (edit the paths at the top of the scripts if yours differs): `datasets/bdd100k/{images,labels}/...`, `datasets/bdd100k_labels_images_val.json/...`, `datasets/dawn/...`.

## Setup
`pip install -r requirements.txt` (Python 3.11; torch/torchvision CUDA 12.1 builds; full freeze in `environment_freeze.txt`).

## Pipeline (run from this folder, in this order)
| Step | Scripts |
|---|---|
| 1. Test subset (2,000 -> 1,250 daytime) | `prepare_bdd100k_gt.py`, `select_bdd100k_subset.py`, `check_bdd_labels.py`, `create_daytime_subset.py`, `check_timeofday_subset.py`, `create_daytime_gt.py` |
| 2. Training data (7 classes, 62,785 train / 6,976 dev) | `prepare_bdd100k_train.py`, `prepare_yolo_bdd100k.py`, `prepare_yolo_finetune_split.py` |
| 3. Fine-tuning | `train_ultralytics.py` (YOLOv8n, RT-DETR-L), `train_faster_rcnn_bdd100k.py`, `train_retinanet_bdd100k.py` |
| 4. Corruptions | `generate_corruptions.py` (+ `make_corruption_contact_sheet.py` for an overview image) |
| 5. Inference | `run_corruption_benchmark.py`, `common_inference.py`; `replace_model_predictions.py` and `merge_v1_predictions.py` merge per-model prediction files into one set |
| 6. Evaluation | `evaluate_corruption_results.py` (AP, rPC, bootstrap), `compare_finetune_effect.py` (paired zero-shot vs fine-tuned) |
| 7. DAWN | `convert_dawn_to_csv.py`, `prepare_dawn_evaluation.py`, `prepare_dawn_flat_images.py`, `evaluate_dawn_v2.py`, `view_dawn_boxes.py` |
| 8. Paper tables and figures | `build_paper_outputs.py`, `make_qualitative_figures.py` |

All scripts print their arguments with `--help`. Seeds: 42 everywhere.

## Provided results
`results/eval_final` (fine-tuned), `results/eval_all_daytime_zeroshot` (zero-shot), `results/finetune_effect_final`, `results/dawn_final` and `paper_outputs/` (all paper tables as CSV/LaTeX and figures).

## Fine-tuned weights
Link: TODO. The Ultralytics models (YOLOv8n, RT-DETR-L) are subject to the Ultralytics license (AGPL-3.0 unless a separate license is obtained); the torchvision models follow the licenses of their COCO-pretrained weights.

## Notes
- One training run per model; bootstrap intervals (200 resamples) cover test-set sampling only.
- `train_ultralytics.py` was written from the runs' `args.yaml`; the original runs were started with the Ultralytics API/CLI using the same arguments.
- Cite BDD100K (Yu et al., CVPR 2020) and DAWN (Kenk & Hassaballah, 2020) when using the data.
