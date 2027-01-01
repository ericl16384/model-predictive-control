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
1. **Fetch & isolate:** Fetch the PR branch locally (`git fetch origin pull/<N>/head:pr-<N>`) and check it out without modifying `main`.
2. **Review & smoke test:** Inspect commits, diffs, scope, edge cases, and repo conventions, and run existing tests plus targeted smoke checks.
3. **Track TODOs first:** Record any issues worth fixing and follow-up items in `README.md` under `## TODO` (never as inline `TODO` comments in code) and commit them on the PR branch.
4. **Plan, fix & test:** Make a focused plan to address the recorded TODOs, implement the scoped fixes and targeted automated tests, remove completed TODO bullets from `README.md` (keeping broader follow-ups open), and commit the changes on the PR branch.
5. **Verify & ask before merging:** Re-run the checks and tests to confirm everything passes, then present a concise summary and ask the user for explicit authorization before merging into `main` (do not merge or push unprompted).
6. **Manual verification commands in PR descriptions:** When creating a pull request, always include relevant, runnable terminal command(s) that let the reviewer manually verify the specific change or bug fix (for example, for an obstacle-stalling fix, include a command that starts the car slightly upstream of the affected obstacle so the reviewer can directly watch it pass).


