# Fails unless merging -Head into -Base would be a release: Head's pyproject.toml
# version is greater than Base's, no tag v<version> exists yet, and Head holds the
# release note release_notes/<version>.md. Every merge into main is a release, so
# the "Release version is new" check runs this on every pull request into main.
# It reads files from git objects only and runs nothing from Head.
#
#   ./scripts/Test-ReleaseVersion.ps1 -Base origin/main -Head origin/develop

param(
    [Parameter(Mandatory)][string]$Base,
    [Parameter(Mandatory)][string]$Head
)

$ErrorActionPreference = "Stop"

$VersionPattern = '(?m)^version = "(\d+\.\d+\.\d+)"'
$ReleaseNotesDirectory = "release_notes"

function Get-Version([string]$Ref) {
    $text = (git show "${Ref}:pyproject.toml") -join "`n"
    if ($LASTEXITCODE -ne 0) {
        throw "Cannot read pyproject.toml at '$Ref'."
    }
    $match = [regex]::Match($text, $VersionPattern)
    if (-not $match.Success) {
        throw "No X.Y.Z version in pyproject.toml at '$Ref'."
    }
    return $match.Groups[1].Value
}

$baseVersion = Get-Version $Base
$headVersion = Get-Version $Head
if ([version]$headVersion -le [version]$baseVersion) {
    Write-Error "Every merge into main is a release: the version must rise above $baseVersion (it is $headVersion). Bump it on develop first."
    exit 1
}

git fetch --quiet --tags origin
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
git rev-parse --quiet --verify "refs/tags/v$headVersion" | Out-Null
if ($LASTEXITCODE -eq 0) {
    Write-Error "Tag v$headVersion already exists: choose a new version."
    exit 1
}

$notes = "$ReleaseNotesDirectory/$headVersion.md"
git cat-file -e "${Head}:$notes" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Release note '$notes' is missing at '$Head'."
    exit 1
}

Write-Output "Release $baseVersion -> $headVersion, notes in $notes."
exit 0
