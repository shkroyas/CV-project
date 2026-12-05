---
description: Start-of-session sync — pull, test, and show what my teammate changed
---
1. `git fetch --all` and `git status`. If my branch is behind `main`, rebase onto it (ask me before resolving conflicts).
2. Summarise commits on `main` since my last session (`git log --since="2 days ago" --oneline main`) in plain words,
   grouped by person, and list open PRs with `gh pr list` (if `gh` is set up) that need my review.
3. Run `make test` (and `cd mobile && flutter test` if the app exists). Report failures with the likely cause.
4. Read PLAN.md and tell me which unchecked tasks are mine for today (owner A or B — ask me which I am if unknown).
