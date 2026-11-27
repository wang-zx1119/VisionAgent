$ErrorActionPreference='Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $env:UV_CACHE_DIR="$PWD/.local/uv"
    uv pip install --python .venv/Scripts/python.exe --no-deps 'git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a' 'git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37'
    if ($LASTEXITCODE -ne 0) { throw 'MoGe v2 package installation failed.' }
    .venv/Scripts/python.exe -m scripts.models moge2
    if ($LASTEXITCODE -ne 0) { throw 'MoGe v2 weight installation failed.' }
} finally {
    Pop-Location
}
