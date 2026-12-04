param(
    [string]$OutputDir = 'experiments/minigpt_125m',
    [string]$ResultsDir = 'evaluation/results/minigpt_125m',
    [string]$Dataset = 'data/processed/wikitext_31m'
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    foreach ($stage in @('memory','overfit','pretrain')) {
        Write-Output "125M pilot stage: $stage"
        & .\.venv\Scripts\python.exe -m training.scale_pilot --stage $stage --output-dir $OutputDir --results-dir $ResultsDir --dataset $Dataset
        if ($LASTEXITCODE -ne 0) { throw "125M $stage stage failed; later stages were not started." }
    }
    & .\.venv\Scripts\python.exe -m evaluation.report_scale_pilot --experiment-dir $OutputDir --results-dir $ResultsDir
    if ($LASTEXITCODE -ne 0) { throw '125M report export failed.' }
}
finally { Pop-Location }
