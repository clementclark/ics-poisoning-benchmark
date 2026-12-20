# Runs every revision experiment for the Computers & Security reviews, in priority order.
# Safe to stop (Ctrl+C) and start again: finished cells are skipped.
# Usage, from the project folder with the venv active:
#   powershell -ExecutionPolicy Bypass -File .\run_revision.ps1            # everything
#   powershell -ExecutionPolicy Bypass -File .\run_revision.ps1 -Step 2    # one step only
param([int]$Step = 0)
$ErrorActionPreference = "Continue"
$Q = "0.999"
$Plants = @("swat", "hai", "wadi")
function Run($n) { return ($Step -eq 0 -or $Step -eq $n) }

if (Run 1) {  # checks, environment, dataset report (minutes)
  python scripts\12_causality_check.py | Tee-Object results\causality_check.txt
  python scripts\14_env_report.py
  foreach ($p in $Plants) { python scripts\10_dataset_report.py --dataset $p | Tee-Object "results\dataset_report_$p.txt" }
}
if (Run 2) {  # poison disjoint from scored samples, 5 detectors (main must-fix; longest step)
  foreach ($p in $Plants) { python scripts\08_revision.py --dataset $p --exp disjoint --quantile $Q }
}
if (Run 3) {  # canary check and poisoned threshold window
  foreach ($p in $Plants) {
    python scripts\08_revision.py --dataset $p --exp canary --quantile $Q
    python scripts\08_revision.py --dataset $p --exp valpoison --quantile $Q
  }
}
if (Run 4) {  # budget in proportion to event length + lambda ablation
  foreach ($p in $Plants) { python scripts\08_revision.py --dataset $p --exp budget --quantile $Q }
}
if (Run 5) {  # 99.5th-percentile check on SWaT and WADI (HAI was done on Dec 17)
  foreach ($p in @("swat", "wadi")) {
    python scripts\02_run_clean.py --dataset $p --seeds 5 --quantile 0.995 --detectors pca ae lstm_ae ocsvm knn
    python scripts\03_run_poisoning.py --dataset $p --seeds 5 --budgets 0.05 --quantile 0.995 --detectors pca ae lstm_ae ocsvm knn
  }
}
if (Run 6) {  # new detectors: LSTM forecaster and USAD
  foreach ($p in $Plants) { python scripts\08_revision.py --dataset $p --exp disjoint --quantile $Q --detectors lstm_fc usad }
}
if (Run 7) {  # SWaT with all analyser channels kept (needs the raw SWaT files in data\raw\swat)
  if (-not (Test-Path data\processed\swat_ait.npz)) { python scripts\01_prepare_data.py --dataset swat --downsample 10 --out swat_ait }
  python scripts\10_dataset_report.py --dataset swat_ait | Tee-Object results\dataset_report_swat_ait.txt
  python scripts\08_revision.py --dataset swat_ait --exp disjoint --quantile $Q
}
if (Run 8) {  # subspace test (PCA only, fast) and cost
  python scripts\09_subspace.py --dataset hai --targets 3 7 15 29 --quantile $Q
  python scripts\09_subspace.py --dataset swat --targets 3 7 15 --quantile $Q
  python scripts\09_subspace.py --dataset wadi --targets 3 5 7 --quantile $Q
  foreach ($p in $Plants) { python scripts\13_cost.py --dataset $p }
}
if (Run 9) {  # optimised bilevel attack on PCA (Reviewer 3); own step, safe to run after the rest
  foreach ($p in $Plants) { python scripts\11_bilevel.py --dataset $p --quantile $Q }
}
if ($Step -eq 0 -or $Step -eq 10) {  # pack results to send back
  Compress-Archive -Force -Path results\*_rev_*.csv, results\*_clean.csv, results\*_poison.csv, results\*.txt -DestinationPath revision_results.zip
  Write-Host "Send revision_results.zip"
}
