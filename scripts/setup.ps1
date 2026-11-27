[CmdletBinding()]
param([ValidateSet('cpu','cuda-low','cuda','remote')][string]$Profile = 'cpu')

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    Get-Command uv -ErrorAction Stop | Out-Null
    if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = "$PWD/.local/uv" }
    if (-not $env:UV_PYTHON_INSTALL_DIR) { $env:UV_PYTHON_INSTALL_DIR = "$PWD/.local/python" }
    $env:UV_PYTHON_BIN_DIR = "$PWD/.local/bin"
    $env:npm_config_cache = "$PWD/.local/npm-cache"

    uv python install 3.12.16 --no-bin
    if ($LASTEXITCODE) { throw 'Python installation failed.' }
    if (-not (Test-Path '.venv/Scripts/python.exe')) {
        uv venv .venv --python 3.12.16 --managed-python
        if ($LASTEXITCODE) { throw 'Virtual environment creation failed.' }
    }
    $python = '.venv/Scripts/python.exe'
    uv pip install --python $python -r requirements.lock
    if ($LASTEXITCODE) { throw 'Python dependency installation failed.' }
    uv pip install --python $python "pywin32==312"
    if ($LASTEXITCODE) { throw 'Windows DPAPI dependency installation failed.' }
    if ($Profile -ne 'remote') {
        $index = if ($Profile -eq 'cpu') { 'cpu' } else { 'cu128' }
        uv pip install --python $python --index-url "https://download.pytorch.org/whl/$index" -c requirements-torch.txt "torch==2.10.0+$index" "torchvision==0.25.0+$index"
        if ($LASTEXITCODE) { throw 'PyTorch installation failed.' }
        & $python -m scripts.download_model
        if ($LASTEXITCODE) { throw 'Model download failed.' }
    }
    & "$PSScriptRoot/build.ps1" -Install
    if (-not (Test-Path '.env')) {
        (Get-Content -Raw '.env.example').Replace('DEVICE=auto', "DEVICE=$Profile") |
            Set-Content -Encoding utf8 '.env'
    }
    & $python -m scripts.diagnose
    if ($LASTEXITCODE) { throw 'Environment diagnosis failed.' }
} finally {
    Pop-Location
}
