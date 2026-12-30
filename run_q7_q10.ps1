# Launcher PowerShell per AML Project 3 - Sezione 3.4 (Q7-Q10, Tracking 3D)
# Eseguire dalla root di DAAI_project3 (dopo aver estratto anche i file di Sezione 3.3):
#   powershell -ExecutionPolicy Bypass -File .\run_q7_q10.ps1

param(
    [string]$DepthSource = "depth_anything",
    [string]$DepthModel = "depth-anything/Depth-Anything-V2-Small-hf",
    [string]$Dinov3Model = "facebook/dinov2-with-registers-small",
    [int]$NumFrames = 12,
    [int]$MaxPoints = 64,
    [int]$MaxSide = 512,
    [string]$IntrinsicsMode = "gt",
    [string]$QualClip = "basketball_20",
    [switch]$SkipCoTracker3,
    [switch]$SkipVGGT
)

$ErrorActionPreference = "Stop"

Write-Host "=== AML Project 3 - Sezione 3.4 (Q7-Q10, 3D, fast mode) ===" -ForegroundColor Cyan

if (-not (Test-Path "dataset\tapvid3d_minival")) {
    Write-Host "ERRORE: manca la cartella dataset\tapvid3d_minival con le clip .npz!" -ForegroundColor Red
    exit 1
}

python -c "import transformers" 2>$null
if ($LASTEXITCODE -ne 0) {
    pip install transformers
}

$extra = @()
if ($SkipCoTracker3) { $extra += "--skip-cotracker3" }
if ($SkipVGGT) { $extra += "--skip-vggt" }

python -m utils.run_q7_q10_3d --num-frames $NumFrames --max-points $MaxPoints --max-side $MaxSide --depth-source $DepthSource --depth-model $DepthModel --dinov3-model $Dinov3Model --intrinsics-mode $IntrinsicsMode --use-q2-reference @extra

python -m utils.plot_q7_q10 --clip $QualClip

Write-Host "Completato! Output 3D pronti in outputs\q7_q10_3d\" -ForegroundColor Cyan
Get-ChildItem "outputs\q7_q10_3d" | Select-Object Name, Length
