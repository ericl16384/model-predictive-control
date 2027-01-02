# Agent Instructions

## Communication and Decision Making
- Do not present a quiz, instead let the user respond as free response.

## TODO Tracking
- Do **not** put `TODO` comments in source code.
- Record all `TODO` items in the `## TODO` section of `README.md` instead.
- When removing support for legacy features, record the removal in the `## TODO` section of `README.md`.

## Documentation & Stage Handoffs
- Use `README.md` as the baseline ground truth for the project: add TODOs, plan solving immediate (currently active) TODOs, and accurately document the current implementation.
- Whenever implementing a feature, fix, or TODO, **always update `README.md` before editing code, and update it again after writing the code** so `README.md` always maintains perfect parity with the current project status.
- Keep future ideas and brainstorming in `brainstorming.md`.
- When completing a stage and handing off to the next, suggest writing a local `README.md` inside the finished stage folder to consolidate an accurate representation of that stage's implementation, including both implementation details and the updates/upgrades implemented since the previous stage.

## Pull Request Workflow (Small-Blast-Radius, Easily Reversible Merges)

### Remote Agent Role (e.g., `antigravity.google.com`)
- Work on a dedicated feature branch; never commit or push directly to `main`.
- Follow all repository rules in `AGENTS.md`, including updating `README.md` before/after code edits and recording TODOs only under `## TODO` in `README.md` (never as inline `TODO` comments in code).
- Open a pull request against `main` with a clear summary of changes, tests/checks run, and any open follow-ups.
- **Manual verification commands in PR descriptions:** When creating a pull request, always include relevant, runnable terminal command(s) that let the reviewer manually verify the specific change or bug fix (for example, for an obstacle-stalling fix, include a command that starts the car slightly upstream of the affected obstacle so the reviewer can directly watch it pass).
- Never merge the PR (not even fast-forward), never enable auto-merge, and never push to `main`.

### Local Agent Role (VS Code Local Review)
- **Trust boundary:** Only run the local checkout/test workflow on branches pushed directly to `origin` (same-repo branches authored by `@ericl16384` or your own remote agent). **Never** use `git fetch origin pull/<N>/head` by default (a PR-number typo can pull an untrusted external fork), and **never** check out or run local commands/tests on an external fork PR (`isCrossRepository == true`). Review external fork PRs read-only first (checking especially for changes to `AGENTS.md`, `.agents/`, `.github/`, `.vscode/`, or scripts) and run their tests only in a disposable sandbox (GitHub Actions after manual approval, GitHub Codespaces, or an offline Docker container).
1. **Fetch & isolate by branch name:** Fetch the same-repo PR branch directly (`git fetch origin <branch>`) and check it out locally (`git switch <branch>` or `git checkout -B <branch> origin/<branch>`) without modifying `main`.
2. **Review & smoke test:** Inspect commits and diffs (`git log main..<branch>`, `git diff main...<branch>`), verify no unexpected changes to security-sensitive files (`AGENTS.md`, `.agents/`, `.github/`, `.vscode/`), check scope/edge cases/repo conventions, and run existing tests plus targeted smoke checks.
3. **Track TODOs first:** Record any issues worth fixing and follow-up items in `README.md` under `## TODO` (never as inline `TODO` comments in code) and commit them on `<branch>`.
4. **Plan, fix & test:** Make a focused plan to address the recorded TODOs, implement the scoped fixes and targeted automated tests, remove completed TODO bullets from `README.md` (keeping broader follow-ups open), and commit the changes on `<branch>`.
5. **Verify & ask before merging:** Re-run the checks and tests to confirm everything passes, then present a concise summary and ask the user for explicit authorization before merging into `main` or pushing (do not merge or push unprompted).
6. **Non-fast-forward merge on explicit authorization:** After explicit user approval, switch to `main` and merge with `git merge --no-ff <branch> -m "Merge PR #<N>: <short summary>"` (never fast-forward, never auto-merge) so every PR merge is a single, easily reversible commit (`git revert -m 1 <merge-sha>`). Only run `git push` (and delete the local `<branch>`) when explicitly authorized.


