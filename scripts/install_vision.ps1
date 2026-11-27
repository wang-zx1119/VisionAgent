[CmdletBinding()]
param([ValidateSet('all','image','video','spatial','ocr','mcp')][string]$Profile='all')
$ErrorActionPreference='Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $env:UV_CACHE_DIR="$PWD/.local/uv"
    $requirements = @{
        all='vision-all'
        image='vision-image'
        video='vision-video'
        spatial='vision-spatial'
        ocr='vision-ocr'
        mcp='vision-mcp'
    }
    $python='.venv/Scripts/python.exe'
    uv pip install --python $python -r "locks/$($requirements[$Profile]).txt"
    if ($LASTEXITCODE -ne 0) { throw "Optional profile installation failed." }
    if ($Profile -in 'all','video') {
        uv pip install --python $python --no-deps 'supervision==0.26.1'
        if ($LASTEXITCODE -ne 0) { throw "Supervision installation failed." }
    }
    if ($Profile -in 'all','ocr') {
        uv pip install --python $python --no-deps 'rapidocr-onnxruntime==1.4.4'
        if ($LASTEXITCODE -ne 0) { throw "RapidOCR installation failed." }
    }
} finally {
    Pop-Location
}
