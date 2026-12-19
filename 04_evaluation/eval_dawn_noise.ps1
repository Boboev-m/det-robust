# DAWN evaluation of one fine-tuned model (e.g. a noise-augmented one) against
#   (a) a baseline fine-tuned model of the same detector  -> noise minus baseline, paired 95% CI
#   (b) the zero-shot model                              -> noise minus zero-shot, paired 95% CI
# plus person-only AP split by two-wheeler presence (same as the rider diagnostic).
#
# Run from the repository root (venv active). Examples:
#   04_evaluation\eval_dawn_noise.ps1 -Model faster_rcnn -Tag fr_noise_s42 -Weights runs\faster_rcnn_noise_s42\best.pth
#   04_evaluation\eval_dawn_noise.ps1 -Model retinanet   -Tag rn_noise_s42 -Weights runs\retinanet_noise_s42\best.pth
#   # seed 43 needs the seed-43 BASELINE on DAWN first (inference only), then use it as -Baseline:
#   04_evaluation\eval_dawn_noise.ps1 -Model faster_rcnn -Tag fr_base_s43 -Weights runs\faster_rcnn_s43\best.pth -InferenceOnly
#   04_evaluation\eval_dawn_noise.ps1 -Model faster_rcnn -Tag fr_noise_s43 -Weights runs\faster_rcnn_noise_s43\best.pth -Baseline results\dawn_noise\fr_base_s43.csv
#   # YOLOv8n (after training):
#   04_evaluation\eval_dawn_noise.ps1 -Model yolov8n -Tag yolo_noise_s42 -Weights runs\yolov8n_noise_s42\weights\best.pt
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [Parameter(Mandatory=$true)][string]$Weights,
  [ValidateSet("faster_rcnn","retinanet","yolov8n")][string]$Model = "faster_rcnn",
  [string]$Baseline = "results\dawn_v3_pred\finetuned_tv.csv",   # seed-42 baselines (all models in one file); yolov8n: results\dawn_v3_pred\finetuned.csv
  [string]$ZeroShot = "results\dawn_v3_pred\zeroshot_tv.csv",    # yolov8n: results\dawn_v3_pred\zeroshot.csv
  [string]$Images = "data\dawn_eval\images",
  [string]$GT = "data\dawn_gt.csv",
  [string]$Manifest = "data\dawn_eval\dawn_images.csv",
  [switch]$InferenceOnly
)
$ErrorActionPreference = "Stop"
if ($Model -eq "yolov8n") {
  if ($PSBoundParameters.ContainsKey("Baseline") -eq $false) { $Baseline = "results\dawn_v3_pred\finetuned.csv" }
  if ($PSBoundParameters.ContainsKey("ZeroShot") -eq $false) { $ZeroShot = "results\dawn_v3_pred\zeroshot.csv" }
  $wflag = "--yolo-weights"
} elseif ($Model -eq "retinanet") { $wflag = "--retina-weights" } else { $wflag = "--faster-weights" }

$out = "results\dawn_noise"
New-Item -ItemType Directory -Force $out | Out-Null
$pred = "$out\$Tag.csv"

Write-Host "== 1/4 inference on DAWN (conf 0.001, same as the paper's DAWN predictions)"
python 04_evaluation\common_inference.py --source $Images --models $Model $wflag $Weights --conf 0.001 --output $pred
if ($InferenceOnly) { Write-Host "Inference only: wrote $pred"; exit 0 }

Write-Host "== 2/4 new model minus BASELINE (baseline sits in the 'zeroshot' slot of the script)"
python 04_evaluation\evaluate_dawn_v2.py --gt $GT --manifest $Manifest --zeroshot $Baseline --finetuned $pred `
  --bootstrap 200 --output-dir "$out\${Tag}_vs_baseline"

Write-Host "== 3/4 new model minus ZERO-SHOT"
python 04_evaluation\evaluate_dawn_v2.py --gt $GT --manifest $Manifest --zeroshot $ZeroShot --finetuned $pred `
  --bootstrap 200 --output-dir "$out\${Tag}_vs_zeroshot"

Write-Host "== 4/4 person AP with / without two-wheelers (new model minus baseline)"
python 04_evaluation\dawn_person_split.py --gt $GT --zeroshot $Baseline --finetuned $pred `
  --output-dir "$out\${Tag}_person_split"

Write-Host "Done. Send me: $out\${Tag}_vs_baseline\dawn_finetune_effect.csv, $out\${Tag}_vs_baseline\dawn_results.csv,"
Write-Host "  $out\${Tag}_vs_zeroshot\dawn_finetune_effect.csv, $out\${Tag}_person_split\dawn_person_split.csv"
