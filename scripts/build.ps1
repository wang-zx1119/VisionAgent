[CmdletBinding()]
param([switch]$Install)

$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/frontend.ps1"
Push-Location (Split-Path $PSScriptRoot -Parent)
$previousCache = $env:npm_config_cache
try {
    $env:npm_config_cache = "$PWD/.local/npm-cache"
    if ($Install -or -not (Test-Path -LiteralPath 'apps/web/node_modules/vite')) {
        Invoke-StudioNpm -Arguments @('ci') -Bootstrap
    }
    Invoke-StudioNpm -Arguments @('run','build')
} finally {
    $env:npm_config_cache = $previousCache
    Pop-Location
}
