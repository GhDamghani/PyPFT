# Installs the coding-agent guards for this clone. The policy is agent-neutral:
#
# - AGENTS.md states the branch rules, read by any agent that reads it;
# - the pre-commit, pre-merge-commit and pre-push git hooks (scripts/forbid_branch.py)
#   refuse commits, merges and pushes on main and develop for every agent and person;
# - scripts/agent_guards.json lists the shell commands no agent may run.
#
# This script turns agent_guards.json into the deny rules of each agent whose
# permission file format is known, merging into the existing file without removing
# anything. Supported so far: Claude Code (.claude/settings.json, gitignored). Other
# agents rely on AGENTS.md and the git hooks. Safe to re-run.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Policy = Get-Content -Raw (Join-Path $PSScriptRoot "agent_guards.json") | ConvertFrom-Json
$Patterns = @($Policy.forbidden_commands)

# ----------------------------------------------------------------------------------------
# Claude Code: permissions.deny rules per shell tool
# ----------------------------------------------------------------------------------------

function Install-ClaudeCodeGuard {
    $settingsPath = Join-Path $RepoRoot ".claude/settings.json"
    $rules = foreach ($tool in @("Bash", "PowerShell")) {
        foreach ($pattern in $Patterns) { "$tool($pattern)" }
    }
    if (Test-Path $settingsPath) {
        $settings = Get-Content -Raw $settingsPath | ConvertFrom-Json -AsHashtable
    }
    else {
        New-Item -ItemType Directory -Force (Split-Path -Parent $settingsPath) | Out-Null
        $settings = @{}
    }
    if (-not $settings.ContainsKey("permissions")) {
        $settings["permissions"] = @{}
    }
    $existing = @($settings["permissions"]["deny"] | Where-Object { $_ })
    $added = @($rules | Where-Object { $_ -notin $existing })
    $settings["permissions"]["deny"] = @($existing + $added)
    $settings | ConvertTo-Json -Depth 32 | Set-Content -Encoding utf8NoBOM $settingsPath
    Write-Host "Claude Code: $($added.Count) deny rule(s) added to $settingsPath"
}

Install-ClaudeCodeGuard
