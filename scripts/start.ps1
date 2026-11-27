[CmdletBinding()]
param([ValidateRange(1024,65535)][int]$Port = 8765, [switch]$TestMode)

$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/frontend.ps1"
Push-Location (Split-Path $PSScriptRoot -Parent)
$oldMode = $env:PROVIDER_MODE
try {
    if (-not (Test-Path '.venv/Scripts/python.exe')) { throw 'Run scripts/setup.ps1 first.' }
    $buildState = Get-StudioBuildState
    if ($buildState -eq 'missing') { throw 'Run scripts/build.ps1 -Install to build Studio first.' }
    if ($buildState -eq 'stale') { Write-Warning 'Source is newer than the frontend build. Run scripts/build.ps1 to rebuild.' }
    New-Item -ItemType Directory -Force var/run | Out-Null
    $record = "var/run/studio-$Port.json"
    if (Test-Path $record) {
        $saved = Get-Content -Raw $record | ConvertFrom-Json
        $previous = Get-Process -Id $saved.id -ErrorAction SilentlyContinue
        if ($previous -and $previous.StartTime.ToFileTimeUtc().ToString() -eq $saved.start) {
            throw "VisionAgent already has a process on port $Port."
        }
    }
    $busy = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object Port -eq $Port
    if ($busy) { throw "Port $Port is in use." }
    if ($TestMode) { $env:PROVIDER_MODE = 'test' }
    $launch = @{
        FilePath = (Resolve-Path '.venv/Scripts/python.exe')
        ArgumentList = @('-m','uvicorn','apps.api.main:app','--host','127.0.0.1','--port',"$Port")
        WorkingDirectory = $PWD.Path
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = "var/run/studio-$Port.out.log"
        RedirectStandardError = "var/run/studio-$Port.err.log"
    }
    $process = Start-Process @launch
    @{id = $process.Id; start = $process.StartTime.ToFileTimeUtc().ToString()} |
        ConvertTo-Json | Set-Content -LiteralPath $record
    $url = "http://127.0.0.1:$Port"
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        if ($process.HasExited) { break }
        try {
            $result = Invoke-RestMethod "$url/api/health" -TimeoutSec 1
            if ($result.status -eq 'ok') {
                Write-Output "VisionAgent Studio $($result.version) · $url"
                Write-Output "Python: $($launch.FilePath) · Frontend: $buildState"
                try {
                    $summary = Invoke-RestMethod "$url/api/system" -TimeoutSec 20
                    Write-Output "Device: $($summary.detector.selected_device) · LLM configured: $($summary.provider.llm_ready) · VLM configured: $($summary.provider.vlm_ready)"
                } catch {
                    Write-Warning 'Studio is running. Device and provider diagnostics are unavailable.'
                }
                return
            }
        } catch {
            Start-Sleep -Milliseconds 350
        }
    }
    & "$PSScriptRoot/stop.ps1" -Port $Port
    throw "Could not start VisionAgent. See var/run/studio-$Port.err.log."
} finally {
    $env:PROVIDER_MODE = $oldMode
    Pop-Location
}
