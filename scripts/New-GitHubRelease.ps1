# Tags the checked-out commit v<pyproject version> and publishes a GitHub Release
# with release_notes/<version>.md as its notes. Runs on every push to main
# (publish.yml), since every merge into main is a release. Fails if the tag
# exists. Writes tag=<tag> to $GITHUB_OUTPUT when set, for the workflow's later
# jobs. Needs GH_TOKEN.

$ErrorActionPreference = "Stop"

$ReleaseNotesDirectory = "release_notes"

$version = (uv version --short).Trim()
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
$tag = "v$version"
$notes = "$ReleaseNotesDirectory/$version.md"
if (-not (Test-Path $notes)) {
    Write-Error "Release note '$notes' is missing."
    exit 1
}

git fetch --quiet --tags origin
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
git rev-parse --quiet --verify "refs/tags/$tag" | Out-Null
if ($LASTEXITCODE -eq 0) {
    Write-Error "Tag $tag already exists: this merge into main did not raise the version."
    exit 1
}

$commit = (git rev-parse HEAD).Trim()
gh release create $tag --target $commit --title "PyPFT $version" --notes-file $notes
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
if ($env:GITHUB_OUTPUT) {
    "tag=$tag" | Out-File -FilePath $env:GITHUB_OUTPUT -Append -Encoding utf8
}
exit 0
