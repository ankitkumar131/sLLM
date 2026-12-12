# Thin wrapper for running sLLM from the project virtual environment.
# Example: .\scripts\sllm.ps1 chat --collection sample

$root = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Virtual environment not found." -ForegroundColor Red
    Write-Host "Run .\scripts\setup.ps1 first." -ForegroundColor Yellow
    exit 1
}

Set-Location $root
& $venvPython -m sllm @args
exit $LASTEXITCODE
