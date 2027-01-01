# Agent Instructions

## Communication and Decision Making
- Do not present a quiz, instead let the user respond as free response.

## TODO Tracking
- Do **not** put `TODO` comments in source code.
- Record all `TODO` items in the `## TODO` section of `README.md` instead.

## Documentation & Stage Handoffs
- Keep actual current implementation details in `README.md`.
- Keep future ideas and brainstorming in `brainstorming.md`.
- When completing a stage and handing off to the next, suggest writing a local `README.md` inside the finished stage folder to consolidate an accurate representation of that stage's implementation, including both implementation details and the updates/upgrades implemented since the previous stage.

## Pull Request Workflow (Small-Blast-Radius, Easily Reversible Merges)
1. **Fetch & isolate:** Fetch the PR branch locally (`git fetch origin pull/<N>/head:pr-<N>`) and check it out without modifying `main`.
2. **Review & smoke test:** Inspect commits, diffs, scope, edge cases, and repo conventions, and run existing tests plus targeted smoke checks.
3. **Track TODOs first:** Record any issues worth fixing and follow-up items in `README.md` under `## TODO` (never as inline `TODO` comments in code) and commit them on the PR branch.
4. **Plan, fix & test:** Make a focused plan to address the recorded TODOs, implement the scoped fixes and targeted automated tests, remove completed TODO bullets from `README.md` (keeping broader follow-ups open), and commit the changes on the PR branch.
5. **Verify & ask before merging:** Re-run the checks and tests to confirm everything passes, then present a concise summary and ask the user for explicit authorization before merging into `main` (do not merge or push unprompted).


