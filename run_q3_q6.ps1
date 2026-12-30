# Launcher PowerShell per AML Project 3 - Sezione 3.3 (Q3-Q6)
# Eseguire dalla root di DAAI_project3:
#   powershell -ExecutionPolicy Bypass -File .\run_q3_q6.ps1

param(
    [string]$Dinov3Model = "facebook/dinov3-vits16-pretrain-lvd1689m",
    [int]$NumFrames = 10,
    [switch]$SkipCoTracker3,
    [switch]$UseQ2Reference = $true
)

$ErrorActionPreference = "Stop"

Write-Host "=== AML Project 3 - Sezione 3.3 (Q3-Q6) ===" -ForegroundColor Cyan

# Verifica dataset DAVIS
if (-not (Test-Path "dataset\tapvid_davis\tapvid_davis.pkl")) {
    Write-Host "Dataset TAP-Vid-DAVIS non trovato. Eseguo download..." -ForegroundColor Yellow
    python -m utils.download_tapvid
}

# Dipendenze aggiuntive leggere (non tocca PyTorch CUDA gia installato)
Write-Host "Controllo pacchetto transformers..." -ForegroundColor Gray
python -c "import transformers" 2>$null
if ($LASTEXITCODE -ne 0) {
    pip install transformers
}

$q2Flag = @()
if ($UseQ2Reference) { $q2Flag = @("--use-q2-reference") }

if ($SkipCoTracker3) {
    $methods = "lk,dinov3_sim,dinov3_proto,lk_dinov3,dinov3_cv"
    Write-Host "Eseguo le 5 baseline leggere (LK + 4 DINOv3)..." -ForegroundColor Green
} else {
    $methods = "all"
    Write-Host "Eseguo tutte le 6 baseline (LK + 4 DINOv3 + CoTracker3)..." -ForegroundColor Green
}

python -m utils.run_q3_q6_2d --methods $methods --num-frames $NumFrames --dinov3-model $Dinov3Model @q2Flag

Write-Host "Generazione figure per il report..." -ForegroundColor Green
python -m utils.plot_q3_q6 --qual-video libby

Write-Host "Completato! Output pronti in outputs/q3_q6_2d/" -ForegroundColor Cyan
Get-ChildItem "outputs\q3_q6_2d" | Select-Object Name, Length
