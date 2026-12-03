param([ValidateRange(1, 65535)][int]$Port = 8002)

& (Join-Path $PSScriptRoot 'start_local_backend.ps1') `
    -Checkpoint 'experiments/wikitext_11m/minigpt-medium_wikipedia_11m.pt' `
    -Port $Port
