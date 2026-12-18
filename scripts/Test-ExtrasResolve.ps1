# Checks that every optional extra in pyproject.toml resolves to wheels on every
# supported CPython (supported_python_versions.txt) and on Linux, Windows and macOS,
# the way a consumer's pip would see it: --no-config leaves out [tool.uv]'s
# constraint-dependencies, which pin only the development environment. An extra
# whose library ships no wheel for one of those combinations, or whose floors
# contradict the runtime dependencies, fails here rather than at a user's install.
# Needs network access to PyPI.
#
# macOS is checked at 14 (Sonoma), the oldest release Apple still updates; uv's
# default for aarch64-apple-darwin is 13, for which finufft ships no wheel.

$ErrorActionPreference = "Stop"
$env:MACOSX_DEPLOYMENT_TARGET = "14.0"

$Platforms = @(
    "x86_64-manylinux_2_28",
    "x86_64-pc-windows-msvc",
    "aarch64-apple-darwin"
)

$root = Split-Path $PSScriptRoot -Parent
$pyproject = Join-Path $root "pyproject.toml"

$extras = @(
    uv run --no-project --quiet python -c @"
import sys, tomllib
with open(sys.argv[1], 'rb') as file:
    print('\n'.join(tomllib.load(file)['project']['optional-dependencies']))
"@ $pyproject
)
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
$versions = @(& (Join-Path $PSScriptRoot "Get-PythonVersions.ps1"))

$failures = @()
foreach ($extra in $extras) {
    foreach ($version in $versions) {
        foreach ($platform in $Platforms) {
            $output = uv pip compile $pyproject --no-config --quiet --no-header `
                --extra $extra --python-version $version --python-platform $platform `
                --only-binary ":all:" 2>&1
            if ($LASTEXITCODE -ne 0) {
                $failures += "$extra, Python $version, $platform"
                Write-Host ($output | Out-String)
            }
            else {
                Write-Host "resolves: $extra, Python $version, $platform"
            }
        }
    }
}

if ($failures.Count -gt 0) {
    Write-Error ("Extras that do not resolve:`n" + ($failures -join "`n"))
    exit 1
}
