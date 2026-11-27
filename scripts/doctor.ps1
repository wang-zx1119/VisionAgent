[CmdletBinding()]
param([ValidateRange(1024,65535)][int]$Port = 8765)

$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/frontend.ps1"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $node = Resolve-StudioNode
    Write-Output "Node: $(& $node --version)"
    $npm = Get-Command npm.cmd,npm.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $npmState = if ($npm) { 'system' } elseif (Test-Path .local/package/bin/npm-cli.js) { 'project CLI' } else { 'run build.ps1 -Install' }
    Write-Output "npm: $npmState"
    Write-Output "Frontend: $(Get-StudioBuildState)"
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 3
        Write-Output "HTTP $Port / VisionAgent $($health.version)"
    } catch {
        $listener = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
            Where-Object Port -EQ $Port
        $portState = if ($listener) { 'occupied by another service' } else { 'available' }
        Write-Output "Port ${Port}: $portState"
    }
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) { throw 'Run scripts/setup.ps1 to create .venv.' }
    & '.venv/Scripts/python.exe' -m scripts.diagnose
    if ($LASTEXITCODE) { throw 'Python diagnostic failed.' }
} finally {
    Pop-Location
}
