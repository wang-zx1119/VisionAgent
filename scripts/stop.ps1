[CmdletBinding()]
param([ValidateRange(1024,65535)][int]$Port = 8765)

$ErrorActionPreference = 'Stop'
$record = Join-Path (Split-Path $PSScriptRoot -Parent) "var/run/studio-$Port.json"
if (-not (Test-Path -LiteralPath $record)) { return }
$saved = Get-Content -Raw -LiteralPath $record | ConvertFrom-Json
$process = Get-Process -Id $saved.id -ErrorAction SilentlyContinue
if ($process -and $process.StartTime.ToFileTimeUtc().ToString() -eq $saved.start) {
    $process.Kill($true)
    if (-not $process.WaitForExit(5000)) { throw "Failed to stop VisionAgent process $($process.Id)." }
}
Remove-Item -LiteralPath $record
Write-Output "VisionAgent stopped on port $Port."
