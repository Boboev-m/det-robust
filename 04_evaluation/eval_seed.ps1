# Evaluate one fine-tuned Faster R-CNN or RetinaNet (clean + 6 main corruptions + 3 unseen noise
# types) and compare it, paired, with a baseline.
# Run from the repository root
#   Faster R-CNN: 04_evaluation\eval_seed.ps1 -Tag noise_s43 -Weights runs\faster_rcnn_noise_s43\best.pth
#   YOLOv8n:      04_evaluation\eval_seed.ps1 -Model yolov8n -Tag yolo_noise_s42 -Weights runs\yolov8n_noise_s42\weights\best.pt
#   RetinaNet:    04_evaluation\eval_seed.ps1 -Model retinanet -Tag rn_noise_s42 -Weights runs\retinanet_noise_s42\best.pth
# Add -SkipCorruptions to redo only the clean inference and the comparison.
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [Parameter(Mandatory=$true)][string]$Weights,
  [ValidateSet("faster_rcnn","retinanet","yolov8n")][string]$Model = "faster_rcnn",
  [string]$ImageRoot = "datasets\bdd100k\images\100k\val",
  [string]$List = "data\bdd100k_main_daytime_1250_images.txt",
  [string]$GT = "data\bdd100k_main_daytime_1250_gt.csv",
  [string]$BaseMain = "results\corruptions_final",
  [string]$BaseUnseen = "",       # default depends on the model
  [string]$BaseClean = "",        # default depends on the model
  [string]$BaseWeights = "",      # only needed if the baseline has no unseen-noise predictions yet
  [switch]$SkipCorruptions
)
$ErrorActionPreference = "Stop"
if ($Model -eq "faster_rcnn") {
  $wflag = "--faster-weights"
  if (-not $BaseUnseen)  { $BaseUnseen  = "results\unseen_baseline_pred" }
  if (-not $BaseClean)   { $BaseClean   = "results\faster_v2_pred\clean\predictions.csv" }
  if (-not $BaseWeights) { $BaseWeights = "runs\faster_rcnn_v2\best.pth" }
} elseif ($Model -eq "yolov8n") {
  $wflag = "--yolo-weights"
  if (-not $BaseUnseen)  { $BaseUnseen  = "results\unseen_baseline_pred_yolo" }
  if (-not $BaseClean)   { $BaseClean   = "results\yolov8n_v2_pred\clean_predictions.csv" }
  if (-not $BaseWeights) { $BaseWeights = "runs\bdd100k_finetune_final\yolov8n_bdd100k\weights\best.pt" }
} else {
  $wflag = "--retina-weights"
  if (-not $BaseUnseen)  { $BaseUnseen  = "results\unseen_baseline_pred_retinanet" }
  if (-not $BaseClean)   { $BaseClean   = "results\retinanet_v2_pred\clean\predictions.csv" }
  if (-not $BaseWeights) { $BaseWeights = "runs\retinanet_v2\best.pth" }
}
$noiseName = "${Model}_noise"
$main = "results\$Tag"; $uns = "results\${Tag}_unseen"
New-Item -ItemType Directory -Force $main, $uns | Out-Null
$cleanCsv = "$main\${Model}_clean_predictions.csv"

Write-Host "== 1/5 clean inference (conf 0.001)"
python 04_evaluation\common_inference.py --source $ImageRoot --image-list $List --models $Model `
  $wflag $Weights --conf 0.001 --output $cleanCsv

if (-not (Test-Path $BaseClean)) {
  Write-Host "== baseline clean predictions missing: running them with $BaseWeights (conf 0.001)"
  New-Item -ItemType Directory -Force (Split-Path $BaseClean) | Out-Null
  python 04_evaluation\common_inference.py --source $ImageRoot --image-list $List --models $Model `
    $wflag $BaseWeights --conf 0.001 --output $BaseClean
}

if (-not $SkipCorruptions) {
  Write-Host "== 2/5 fog, blur, noise (corruptions_main)"
  python 04_evaluation\run_corruption_benchmark.py --corruption-root data\corruptions_main `
    --image-list $List --models $Model $wflag $Weights `
    --corruptions fog motion_blur defocus_blur gaussian_noise --output-root $main
  Write-Host "== 3/5 rain, low light (corruptions_new)"
  python 04_evaluation\run_corruption_benchmark.py --corruption-root data\corruptions_new `
    --image-list $List --models $Model $wflag $Weights `
    --corruptions rain low_light --output-root $main
  Write-Host "== 4/5 unseen noise types"
  python 04_evaluation\run_corruption_benchmark_unseen.py --corruption-root data\corruptions_unseen_noise `
    --image-list $List --models $Model $wflag $Weights `
    --corruptions shot_noise impulse_noise speckle_noise --output-root $uns
}

if (-not (Test-Path "$BaseUnseen\shot_noise\severity_5\predictions.csv")) {
  Write-Host "== baseline has no unseen-noise predictions yet: running them with $BaseWeights"
  python 04_evaluation\run_corruption_benchmark_unseen.py --corruption-root data\corruptions_unseen_noise `
    --image-list $List --models $Model $wflag $BaseWeights `
    --corruptions shot_noise impulse_noise speckle_noise --output-root $BaseUnseen
}

Write-Host "== 5/5 paired comparison with the baseline"
$cm = "results\compare_${Tag}_main"; $cu = "results\compare_${Tag}_unseen"
python 04_evaluation\merge_noise_compare.py --model $Model --baseline-root $BaseMain --noise-root $main `
  --baseline-clean $BaseClean --noise-clean $cleanCsv --output-root $cm `
  --corruptions fog motion_blur defocus_blur gaussian_noise rain low_light
python 04_evaluation\evaluate_corruption_results.py --gt $GT --image-list $List --predictions-root $cm `
  --clean-predictions "$cm\clean_predictions.csv" --models $Model $noiseName `
  --bootstrap 200 --output-dir "results\eval_${Tag}_main"

python 04_evaluation\merge_noise_compare.py --model $Model --baseline-root $BaseUnseen --noise-root $uns `
  --baseline-clean $BaseClean --noise-clean $cleanCsv --output-root $cu `
  --corruptions shot_noise impulse_noise speckle_noise
python 04_evaluation\evaluate_corruption_results.py --gt $GT --image-list $List --predictions-root $cu `
  --clean-predictions "$cu\clean_predictions.csv" --models $Model $noiseName `
  --corruption shot_noise impulse_noise speckle_noise `
  --bootstrap 200 --output-dir "results\eval_${Tag}_unseen"

Write-Host "Done. Send me results\eval_${Tag}_main\ and results\eval_${Tag}_unseen\ (bootstrap_summary.csv, bootstrap_model_comparison.csv)."