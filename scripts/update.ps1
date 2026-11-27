[CmdletBinding()]
param([ValidateSet('cpu','cuda-low','cuda','remote')][string]$Profile)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (-not $Profile -and (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        $configured = & '.venv/Scripts/python.exe' -c "from visionagent.config import Settings; print(Settings.from_env().device)"
        if ($LASTEXITCODE -eq 0 -and $configured -in @('cpu','cuda-low','cuda','remote')) { $Profile = $configured }
    }
    if (-not $Profile) { $Profile = 'cpu' }
    & "$PSScriptRoot/setup.ps1" -Profile $Profile
} finally {
    Pop-Location
}
