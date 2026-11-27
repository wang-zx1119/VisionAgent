function Resolve-StudioNode {
    $node = Get-Command node -CommandType Application -ErrorAction SilentlyContinue
    if (-not $node) { throw 'Install Node.js 22.12+ (or 20.19+) and add it to PATH.' }
    $version = [version]((& $node.Source --version).TrimStart('v'))
    if (($version.Major -eq 20 -and $version -lt [version]'20.19') -or
        ($version.Major -eq 22 -and $version -lt [version]'22.12') -or
        ($version.Major -lt 20) -or $version.Major -eq 21) {
        throw "Node.js $version is too old for this frontend."
    }
    return $node.Source
}

function Invoke-StudioNpm {
    param([Parameter(Mandatory)][string[]]$Arguments, [switch]$Bootstrap)
    $node = Resolve-StudioNode
    $npm = Get-Command npm.cmd,npm.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($npm) {
        & $npm.Source --prefix apps/web @Arguments
    } else {
        $npmCli = '.local/package/bin/npm-cli.js'
        if (-not (Test-Path -LiteralPath $npmCli)) {
            if (-not $Bootstrap) { throw 'npm is unavailable. Run scripts/build.ps1 -Install or scripts/setup.ps1.' }
            New-Item -ItemType Directory -Force .local | Out-Null
            Invoke-WebRequest 'https://registry.npmjs.org/npm/-/npm-11.6.2.tgz' -OutFile .local/npm.tgz
            tar -xf .local/npm.tgz -C .local
            if ($LASTEXITCODE) { throw 'npm bootstrap failed.' }
        }
        & $node $npmCli --prefix apps/web @Arguments
    }
    if ($LASTEXITCODE) { throw "npm $($Arguments[0]) failed (exit $LASTEXITCODE)." }
}

function Get-StudioBuildState {
    $output = Get-Item -LiteralPath 'apps/web/dist/index.html' -ErrorAction SilentlyContinue
    if (-not $output) { return 'missing' }
    $changed = Get-ChildItem 'apps/web/src','apps/web/public' -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object LastWriteTimeUtc -GT $output.LastWriteTimeUtc | Select-Object -First 1
    if ($changed) { return 'stale' }
    $config = Get-Item 'apps/web/package-lock.json','apps/web/index.html','apps/web/vite.config.ts','apps/web/tsconfig.json'
    if ($config | Where-Object LastWriteTimeUtc -GT $output.LastWriteTimeUtc) { return 'stale' }
    return 'ready'
}
