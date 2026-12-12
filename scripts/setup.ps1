# sLLM setup for Windows PowerShell.
# Usage:
#   .\scripts\setup.ps1              # runtime only (RAG + chat + scratch track)
#   .\scripts\setup.ps1 -Train       # runtime + fine-tuning toolchain
#   .\scripts\setup.ps1 -SkipModels  # do not download the Ollama model

[CmdletBinding()]
param(
    [switch]$Train,
    [switch]$SkipModels,
    [switch]$NoOllamaInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "== sLLM setup ==" -ForegroundColor Cyan
Write-Host "Project: $root"

$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    throw "Python was not found on PATH. Install Python 3.10-3.12 and retry."
}
$version = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "Python $version detected"

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Creating virtual environment at .venv ..."
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create the virtual environment." }
}

Write-Host "Upgrading pip ..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

$requirements = if ($Train) { "requirements-train.txt" } else { "requirements.txt" }
Write-Host "Installing dependencies from $requirements (this can take a while) ..."
& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

# ------------------------------------------------------------------- Ollama
$ollamaPath = $null
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaCmd) {
    $ollamaPath = $ollamaCmd.Source
}
elseif (Test-Path (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe")) {
    $ollamaPath = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
}

if (-not $ollamaPath -and -not $NoOllamaInstall) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "Installing Ollama with winget ..."
        winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
        $candidate = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
        if (Test-Path $candidate) { $ollamaPath = $candidate }
    }
    else {
        Write-Warning "winget not available. Install Ollama manually from https://ollama.com/download"
    }
}

function Test-OllamaServer {
    try {
        Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
        return $true
    }
    catch {
        return $false
    }
}

if ($ollamaPath) {
    Write-Host "Ollama found: $ollamaPath"
    if (-not (Test-OllamaServer)) {
        Write-Host "Starting Ollama server in the background ..."
        Start-Process -FilePath $ollamaPath -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
    }
    if ($SkipModels) {
        Write-Host "Skipping model download (-SkipModels)."
    }
    elseif (Test-OllamaServer) {
        Write-Host "Downloading qwen2.5-coder:1.5b (~1.1 GB) ..."
        & $ollamaPath pull qwen2.5-coder:1.5b
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Model download failed. Start the Ollama app, then run: ollama pull qwen2.5-coder:1.5b"
        }
    }
    else {
        Write-Warning "Ollama server did not start. Open the Ollama app, then run: ollama pull qwen2.5-coder:1.5b"
    }
}
else {
    Write-Warning "Ollama is not installed. Your own model still works; only '--baseline' chat needs Ollama."
}

Write-Host ""
Write-Host "== Setup complete ==" -ForegroundColor Green
Write-Host "Check everything:   .\scripts\sllm.ps1 doctor"
Write-Host "Index the sample:   .\scripts\sllm.ps1 ingest --path .\data\corpora\sample\tasklite --collection sample"
Write-Host "Evaluate retrieval: .\scripts\sllm.ps1 eval --collection sample"
Write-Host "Train own model:    .\scripts\sllm.ps1 scratch prepare --hf-dataset codeparrot/codeparrot-clean --max-mb 12"
Write-Host "                    .\scripts\sllm.ps1 scratch train --profile small"
Write-Host "Chat (own model):   .\scripts\sllm.ps1 chat --collection sample"
Write-Host "Baseline (Qwen):    .\scripts\sllm.ps1 chat --baseline --collection sample"
if (-not $Train) {
    Write-Host "Fine-tuning deps:   .\scripts\setup.ps1 -Train"
}
