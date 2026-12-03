param(
    [string]$Checkpoint = "experiments/general_technical_refined/best_checkpoint.pt",
    [ValidateRange(1, 65535)][int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        throw "Checkpoint missing: $Checkpoint. Complete the training run or pass -Checkpoint with an existing model."
    }
    $env:MINIGPT_CHECKPOINT = $Checkpoint
    $env:MINIGPT_TOKENIZER = "tokenizer/tokenizer.json"
    $env:MINIGPT_MODEL_CONFIG = "configs/medium.yaml"
    $env:OMP_NUM_THREADS = "4"
    & .\.venv\Scripts\python.exe -c "import sys, torch, uvicorn; torch.set_num_threads(4); from api.server import create_app; uvicorn.run(create_app(device_name='cpu'), host='127.0.0.1', port=int(sys.argv[1]))" $Port
    if ($LASTEXITCODE -ne 0) { throw "Backend exited with code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
