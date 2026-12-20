# Object-detector robustness to image corruptions (BDD100K, DAWN)

Repository: https://github.com/Boboev-m/det-robust

Archived release (v1.0.0): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25194164.svg)](https://doi.org/10.5281/zenodo.25194164)

Code and result tables for the paper *Does Fine-Tuning on Road-Scene Data Make Object Detectors More Robust? Gains, Failures, and a Noise-Augmentation Remedy*.

Detectors: YOLOv8n, RT-DETR-L (Ultralytics), Faster R-CNN, RetinaNet (torchvision), each zero-shot (COCO weights) and fine-tuned on BDD100K.
Corruptions: fog, rain, low light, motion blur, defocus blur, Gaussian noise, severities 1-5. Test set: 1,250 daytime BDD100K validation images; external check: DAWN (1,027 images).

## Repository layout

```
det-robust/
├── 01_data_preparation/   test subset, training split, DAWN preparation
├── 02_corruptions/        generate the corrupted test images (6 corruptions + 3 unseen noise types)
├── 03_training/           fine-tuning scripts (baseline and noise-augmented)
├── 04_evaluation/         inference, AP / rPC / bootstrap, fine-tuning effect, DAWN, noise-experiment helpers
├── 05_paper_tables/       builds the paper tables and figures from the result files
├── data/                  image-name lists (the images themselves are not included)
├── results/               final result tables (CSV)
├── paper_outputs/         the paper tables (CSV and LaTeX) and the main figures
├── requirements.txt, environment_freeze.txt
└── LICENSE
```

Run every command from the repository root. The numbers in the folder names give the order in which the steps are run.

## Data (not included)
Download from the original sources and follow their terms:
- BDD100K (images and labels): https://www.bdd100k.com/ (distributed under the BDD100K license, copyright The Regents of the University of California).
- DAWN: https://data.mendeley.com/datasets/766ygrbt8y (listed as CC BY-NC 3.0; commercial use/distribution prohibited).

Corrupted images are **not** distributed; regenerate them (deterministic: seeded from image name + corruption + severity).
Included instead: image-name lists (`data/`) and the final result tables (`results/`, `paper_outputs/`).

Expected layout (edit the paths at the top of the scripts if yours differs): `datasets/bdd100k/{images,labels}/...`, `datasets/bdd100k_labels_images_val.json/...`, `datasets/dawn/...`.

## Setup
`pip install -r requirements.txt` (Python 3.11; torch/torchvision CUDA 12.1 builds; full freeze in `environment_freeze.txt`).

## Main experiment (run in this order)
| Step | Folder | Scripts |
|---|---|---|
| 1. Test subset (2,000 -> 1,250 daytime) | `01_data_preparation/` | `prepare_bdd100k_gt.py`, `select_bdd100k_subset.py`, `create_daytime_subset.py`, `create_daytime_gt.py` |
| 2. Training data (7 classes, 62,785 train / 6,976 dev) | `01_data_preparation/` | `prepare_bdd100k_train.py`, `prepare_yolo_bdd100k.py`, `prepare_yolo_finetune_split.py` |
| 3. Fine-tuning | `03_training/` | `train_ultralytics.py` (YOLOv8n, RT-DETR-L), `train_faster_rcnn_bdd100k.py`, `train_retinanet_bdd100k.py` |
| 4. Corruptions | `02_corruptions/` | `generate_corruptions.py` |
| 5. Inference | `04_evaluation/` | `run_corruption_benchmark.py`, `common_inference.py`; `replace_model_predictions.py` and `merge_v1_predictions.py` merge per-model prediction files into one set |
| 6. Evaluation | `04_evaluation/` | `evaluate_corruption_results.py` (AP, rPC, bootstrap), `compare_finetune_effect.py` (paired zero-shot vs fine-tuned) |
| 7. DAWN | `01_data_preparation/`, `04_evaluation/` | `convert_dawn_to_csv.py`, `prepare_dawn_evaluation.py`, `prepare_dawn_flat_images.py`, then `evaluate_dawn_v2.py` |
| 8. Paper tables and figures | `05_paper_tables/` | `build_paper_outputs.py` |

All scripts print their arguments with `--help`. Seeds: 42 (main experiment); 42 and 43 (noise-augmentation experiment).

## Noise-augmentation experiment (second part of the paper)
Gaussian-noise augmentation (probability 0.5, sigma ~ U(0.04, 0.30) on a 0-1 scale, training only) for Faster R-CNN, RetinaNet and YOLOv8n, seeds 42 and 43. The baseline of the same seed is trained with the same script and `--noise-p 0` (the default), so noise is the only difference.

| Step | Command |
|---|---|
| Baseline, seed 43 (seed 42 = step 3 above) | `python 03_training/train_faster_rcnn_bdd100k.py --seed 43 --output-dir runs/faster_rcnn_s43` (same for `train_retinanet_bdd100k.py`; YOLOv8n: `train_ultralytics.py`, change the seed) |
| Noise-augmented | `python 03_training/train_faster_rcnn_bdd100k.py --seed 42 --noise-p 0.5 --output-dir runs/faster_rcnn_noise_s42` (same for RetinaNet). YOLOv8n: `python 03_training/train_ultralytics_noise.py --base-args runs/bdd100k_finetune_final/yolov8n_bdd100k/args.yaml --name yolov8n_noise_s42 --seed 42` |
| Rain and low-light images | `python 02_corruptions/generate_corruptions.py --images datasets/bdd100k/images/100k/val --image-list data/bdd100k_main_daytime_1250_images.txt --output data/corruptions_new --corruptions rain low_light` (fog, blur and Gaussian noise: same command into `data/corruptions_main`) |
| Unseen noise (shot, impulse, speckle) | `python 02_corruptions/generate_unseen_noise.py --images datasets/bdd100k/images/100k/val --image-list data/bdd100k_main_daytime_1250_images.txt --output data/corruptions_unseen_noise` |
| Evaluate one model on BDD100K (clean, 6 corruptions, 3 unseen noises) and compare it with its baseline | `.\04_evaluation\eval_seed.ps1 -Model faster_rcnn -Tag noise_s42 -Weights runs\faster_rcnn_noise_s42\best.pth` (`-Model retinanet` / `yolov8n`; see the header of the script). Uses `merge_noise_compare.py`, `run_corruption_benchmark_unseen.py`, `evaluate_corruption_results.py` |
| Evaluate on DAWN (noise minus baseline, noise minus zero-shot, person split) | `.\04_evaluation\eval_dawn_noise.ps1 -Model faster_rcnn -Tag fr_noise_s42 -Weights runs\faster_rcnn_noise_s42\best.pth` (needs baseline and zero-shot DAWN predictions made with `04_evaluation/common_inference.py --conf 0.001`; see the script header). Uses `dawn_person_split.py` |

Sign convention in the comparison tables: `mean_rPC_diff_a_minus_b` is baseline minus noise-augmented, so a negative value means noise augmentation is better. For a like-for-like comparison, always compare a noise model with the baseline of the same seed.

The two `.ps1` scripts are PowerShell (Windows). On Linux/macOS run the same `python` commands that are written inside them.

## Provided results
`results/eval_final` (fine-tuned), `results/eval_all_daytime_zeroshot` (zero-shot), `results/finetune_effect_final`, `results/dawn_final`, and `paper_outputs/` (paper tables as CSV/LaTeX and the main figures).

## Fine-tuned weights

Download (Zenodo, v1.0.0, CC BY 4.0): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25227080.svg)](https://doi.org/10.5281/zenodo.25227080)

The record holds five zip files: `faster_rcnn.zip`, `retinanet_baseline.zip`, `retinanet_noise.zip`, `rt_detr.zip` and `yolov8n.zip`. Inside each zip there is one folder per checkpoint, named as below, and the weights file in it is `best.pth` (torchvision) or `best.pt` (Ultralytics).

Weights for the paper *Does Fine-Tuning on Road-Scene Data Make Object Detectors More Robust? Gains, Failures, and a Noise-Augmentation Remedy* — code: https://github.com/Boboev-m/det-robust (DOI [10.5281/zenodo.25194164](https://doi.org/10.5281/zenodo.25194164)).

**Naming:** `<model>_<baseline|noise>_<seed>`
- `baseline` = fine-tuned on BDD100K with clean images
- `noise` = same recipe plus Gaussian-noise augmentation (p = 0.5, sigma 0.04–0.30)
- `s42` / `s43` = random seed

Each file is the best checkpoint on the clean development set.

| Model | Format | Runs provided |
|---|---|---|
| Faster R-CNN | torchvision (`.pth`) | baseline + noise, seeds 42 and 43 |
| RetinaNet | torchvision (`.pth`) | baseline + noise, seeds 42 and 43 |
| YOLOv8n | Ultralytics (`.pt`) | baseline + noise, seeds 42 and 43 |
| RT-DETR-L | Ultralytics (`.pt`) | seed 42 only, no noise augmentation |

The Ultralytics models (YOLOv8n, RT-DETR-L) are subject to the Ultralytics license (AGPL-3.0 unless a separate license is obtained); the torchvision models follow the licenses of their COCO-pretrained weights. The dataset (BDD100K) is not included; see its own license.

## Notes
- Final fine-tuned torchvision weights: `runs/faster_rcnn_v2/best.pth` and `runs/retinanet_v2/best.pth` (written by `03_training/train_faster_rcnn_bdd100k.py` / `03_training/train_retinanet_bdd100k.py`); YOLOv8n and RT-DETR-L: `runs/bdd100k_finetune_final/*/weights/best.pt`.
- Images are loaded with their EXIF orientation applied (some DAWN images are stored mirrored with an EXIF tag); the torchvision inference in `04_evaluation/common_inference.py` does this explicitly.
- Inference for AP must use `--conf 0.001` (the script's default of 0.25 is for visualisation).
- Main experiment: one training run per model (seed 42). Noise experiment: two seeds per detector. Bootstrap intervals (200 resamples) cover test-set sampling only.
- `03_training/train_ultralytics.py` was written from the runs' `args.yaml`; the original runs were started with the Ultralytics API/CLI using the same arguments.
- Cite BDD100K (Yu et al., CVPR 2020) and DAWN (Kenk & Hassaballah, 2020) when using the data.

## License
The code in this repository is released under the MIT License (see `LICENSE`). Datasets and model weights keep their own licenses, as described above.
