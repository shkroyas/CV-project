---
description: First-time setup check on a new laptop
---
1. Ask whether I am person A (ML lead) or B (app lead) — see PLAN.md.
2. Check python3 (≥3.10), node, git, `gh` (GitHub CLI), and for person B also `flutter doctor`. List what's missing
   with the install command for my OS. Don't install anything without asking.
3. Install `opencv-python-headless numpy` if missing and run `make test`. Report pass/fail.
4. Check that `NEPALINOTE_WORK` points to the shared Drive folder (Google Drive for desktop path) — help me set it
   in my shell profile if not.
5. Check `huggingface-cli whoami` and `wandb login --verify` (or say how to log in). Never print or commit keys.
6. Tell me my Phase 0 / Phase 1 tasks from PLAN.md.
