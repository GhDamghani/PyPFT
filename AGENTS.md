# Instructions for coding agents

This file is for any coding agent working in this repository (Claude Code, Codex,
Antigravity, or another). `CLAUDE.md` holds the full project guide; the rules below
apply to every agent and override any default behavior.

## Branches

- `main` takes no commits. It changes only when the maintainer merges a
  `develop → main` pull request (merge commit only). Every merge into `main` is a
  release: the pull request must raise the version and add
  `release_notes/<version>.md`, and the merge tags, releases and publishes it.
- `develop` changes only by merging pull requests.
- Work on a feature branch created from `develop`, and open the pull request into
  `develop`. Push the feature branch with an explicit refspec,
  `git push -u origin <branch>`: a branch created from `origin/develop` tracks it, so
  a bare `git push` would target `develop`.
- An agent **never merges a pull request, never enables auto-merge, and never pushes
  to `main` or `develop`**. Merging and releasing are the maintainer's.

## Enforcement

- GitHub rulesets (maintained by the repository admin, outside the repository)
  bind everyone, admins included; a pull request into `main` must come from `develop`
  of this repository (`.github/workflows/main-source.yml`).
- Git hooks from `.pre-commit-config.yaml` (installed by
  `scripts/Install-DevEnvironment.ps1`) refuse commits and merges while on `main` or
  `develop`, and pushes to either, whichever agent or person runs git.
- `scripts/agent_guards.json` lists the shell commands no agent may run;
  `scripts/Install-AgentGuards.ps1` writes them into the permission settings of the
  agents whose format it supports. An agent it does not configure must still obey
  that list.

## Commits and checks

Follow `CLAUDE.md`'s "Commit messages" (imperative subject, no type prefix, one topic
per commit) and run `./scripts/Invoke-QualityGate.ps1` before pushing.

Every commit an agent makes ends with a `Co-Authored-By:` trailer naming that agent
(for example `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, or the
equivalent for Codex, Antigravity or another agent). Never omit it.
