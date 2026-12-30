# Launcher PowerShell per esportare tutti i risultati (Q1-Q10) su Weights & Biases
# Eseguire dalla root di DAAI_project3:
#   powershell -ExecutionPolicy Bypass -File .\export_wandb.ps1 -Project "aml-project3-point-tracking"

param(
    [string]$Project = "aml-project3-point-tracking",
    [string]$Group = "run-locale",
    [string]$Entity = "",
    [switch]$UploadArtifacts,
    [switch]$Offline
)

$ErrorActionPreference = "Stop"

python -c "import wandb" 2>$null
if ($LASTEXITCODE -ne 0) {
    pip install wandb
}

$extra = @()
if ($Entity -ne "") { $extra += @("--entity", $Entity) }
if ($UploadArtifacts) { $extra += "--upload-artifacts" }
if ($Offline) { $extra += @("--mode", "offline") }

python -m utils.export_wandb --project $Project --group $Group @extra
