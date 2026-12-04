param(
    [string]$Checkpoint = "",
    [ValidateRange(1, 65535)][int]$Port = 8003
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Checkpoint) {
    $selectionPath = Join-Path $projectRoot 'experiments/qa_recovery_serving.json'
    if (Test-Path -LiteralPath $selectionPath -PathType Leaf) {
        $selection = Get-Content -LiteralPath $selectionPath -Raw | ConvertFrom-Json
        $Checkpoint = $selection.checkpoint
        $selectedPath = Join-Path $projectRoot $Checkpoint
        if ((Get-FileHash -LiteralPath $selectedPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $selection.checkpoint_sha256) {
            throw 'QA checkpoint differs from the frozen validation selection.'
        }
    } else {
        $Checkpoint = 'experiments/qa_recovery_31m/replay_every_4/best.pt'
    }
}
# A separate port preserves the older research/Wikipedia services.
& (Join-Path $PSScriptRoot "start_local_backend.ps1") -Checkpoint $Checkpoint -Port $Port
