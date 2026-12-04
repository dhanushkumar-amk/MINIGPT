param(
    [string]$Checkpoint = "experiments/qa_recovery_31m/replay_every_4/best.pt",
    [ValidateRange(1, 65535)][int]$Port = 8003
)

# A separate port preserves the older research/Wikipedia services.
& (Join-Path $PSScriptRoot "start_local_backend.ps1") -Checkpoint $Checkpoint -Port $Port
