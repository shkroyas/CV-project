---
description: Add a new banknote denomination (e.g. rs500) end to end
argument-hint: <denom id, e.g. rs500> [path to images]
---
Add the denomination `$ARGUMENTS` to the project. Work on a new branch.

1. Read `config/features.json`, `CLAUDE.md` and `PLAN.md`. Add a block under `denominations` modelled on `rs1000`
   (label like "Rs 500", `hf_repo` null unless a HF dataset exists). If I haven't said which security features are
   visible on each side, default to the rs1000 list and tell me to verify it against real notes.
2. If an image folder was given, check its layout is `<split>/<Side>/<Genuine|Fake>/`. If not, write a script that
   COPIES (never moves) my originals into that layout. Then run `DENOM=<id> SRC=<folder> make prepare crop annotate-init`
   and show me the crop previews.
3. Tell me exactly what to annotate in VIA and the remaining steps (propagate → dataset → train on Colab → eval → export).
   The app picks the new models up from `mobile/assets/models/models.json`; confirm no Dart change is needed.
4. Add a line to PLAN.md under "Later" with the status.
