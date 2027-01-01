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
- Never merge the PR (not even fast-forward), never enable auto-merge, and never push to `main`.

### Local Agent Role (VS Code Local Review)
1. **Fetch & isolate:** Fetch the PR branch locally (`git fetch origin pull/<N>/head:pr-<N>`) and check it out (`git switch pr-<N>` or `git checkout pr-<N>`) without modifying `main`.
2. **Review & smoke test:** Inspect commits and diffs (`git log main..pr-<N>`, `git diff main...pr-<N>`), scope, edge cases, and repo conventions, and run existing tests plus targeted smoke checks.
3. **Track TODOs first:** Record any issues worth fixing and follow-up items in `README.md` under `## TODO` (never as inline `TODO` comments in code) and commit them on `pr-<N>`.
4. **Plan, fix & test:** Make a focused plan to address the recorded TODOs, implement the scoped fixes and targeted automated tests, remove completed TODO bullets from `README.md` (keeping broader follow-ups open), and commit the changes on `pr-<N>`.
5. **Verify & ask before merging:** Re-run the checks and tests to confirm everything passes, then present a concise summary and ask the user for explicit authorization before merging into `main` or pushing (do not merge or push unprompted).
6. **Non-fast-forward merge on explicit authorization:** After explicit user approval, switch to `main` and merge with `git merge --no-ff pr-<N> -m "Merge PR #<N>: <short summary>"` (never fast-forward, never auto-merge) so every PR merge is a single, easily reversible commit (`git revert -m 1 <merge-sha>`). Only run `git push` (and delete the local `pr-<N>` branch) when explicitly authorized.


