# NoteCheck — implementation plan (Nov 28 → Dec 14, presentation from Dec 15)

**Goal:** replicate the paper's pipeline on NepaliNote (auto-crop → VIA annotation → YOLOv8n-seg front/back
models → recall + chi-square), and ship a **simple, near-real-time phone app** that runs the models on-device.

**People:** **A = ML lead** (data, training, evaluation) · **B = App lead** (Flutter app, speed, figures).
Both annotate, both review each other's PRs, both write the report. Tick boxes `[x]` in PRs as you go.

**Tools:** GitHub (private repo, PRs, Issues) · Claude Code on both laptops · Colab Pro (L4) for GPU steps ·
shared Google Drive folder `notecheck_work` for data and runs · Weights & Biases team for live training logs.

## Compressed schedule — finish by Dec 9 (target set Dec 5)

The phase dates below were the original plan. Current targets:

- **Dec 7 (Sun):** A: `make prepare crop annotate-init`, check crop previews. A + B: agree `config/features.json`
  (PR). A annotates front, B annotates back in VIA. A: `make propagate`, `/check-annotations`, `make dataset`.
  Get the dataset onto Drive `notecheck_work` (upload `rs1000/yolo/` from the laptop, or run the notebook's data
  cells on Colab). Start training run 1 on the Colab L4 tonight. B: app skeleton with the default model.
- **Dec 8 (Mon):** A: run 2 (`IMGSZ=480`) and baselines, then `make eval BASELINE=1`, `make figures`, `make export`
  → PR the models. B: swap in our models, `/speed-check`. Both: pick the final model.
- **Dec 9 (Tue):** real-world tests (Phase 4), `make app-apk`, demo video, report draft and slides.
  Use `docs/paper_facts.md` to keep paper facts and our choices apart.

---

## Phase 0 — Setup (Nov 28, both, ~2 h)

- [ ] **A** creates private GitHub repo `notecheck`, pushes this starter, adds **B** as collaborator,
      protects `main` (Settings → Branches → require PR).
- [ ] **A** creates Drive folder `notecheck_work` and shares it with **B** (B: "Add shortcut to My Drive").
      Install *Google Drive for desktop* on both laptops so the folder is local for VIA annotation.
- [ ] **Both** accept the dataset terms on huggingface.co/datasets/rockerritesh/NepaliNote; create a read token.
- [ ] **A** applies for the free **W&B academic plan** with a university email, creates team, invites **B**.
      Both: put `HF_TOKEN`, `WANDB_API_KEY`, `WANDB_ENTITY` and `GH_TOKEN` (GitHub, read-only on the repo) in
      Colab → Secrets; on the laptop, `cp .env.example .env` and fill in the same (no `GH_TOKEN` needed).
      In W&B → Settings → Alerts, turn on email (and Slack if you use it) — you get a message when a
      training run finishes or crashes.
- [ ] **Both** install Claude Code, clone the repo, run `/setup` then `/sync`.
- [ ] **B** installs Flutter + Android Studio (Android SDK), enables USB debugging on the demo phone,
      checks `flutter doctor` is green.

Claude Code prompt (each person, first session):
> Read CLAUDE.md and PLAN.md. I am person A (or B). Run /setup and tell me what's missing on this laptop.

## Phase 1 — Data and annotation (Nov 29 – Dec 1)

- [ ] **A** (Colab or laptop): `make prepare crop annotate-init`. Check `autocrop_preview_*.jpg`; if crops are
      wrong, ask Claude to tune `s02_autocrop.py` (thresholds / template) — show it the preview image.
- [ ] **Both, together (1 h):** look at real Rs 1000 notes and fix the feature list in `config/features.json`
      (which security features are visible in a photo on each side). PR it.
- [ ] **A annotates front, B annotates back** in VIA 2 (`via.html` from robots.ox.ac.uk/~vgg/software/via):
      Project → Load `reference.via.json` → Add local files → polygon per feature, choose name in dropdown →
      save as `reference_annotated.json` in the same Drive folder. ~30 min each.
- [ ] **A:** `make propagate`, then in Claude Code run `/check-annotations`. Fix flagged notes in VIA
      (`review.via.json` → save `review_done.json`). Then `make save-annotations` and PR the JSONs.
- [ ] **A:** `make dataset`.

## Phase 2 — Training (A) and app skeleton (B) in parallel (Dec 2 – Dec 5)

**A — training on the L4 (notebook `notebooks/NoteCheck_Colab.ipynb`):**
- [ ] Run 1, paper setup: `make train` (YOLOv8n-seg, front + back, 50 epochs, 640, batch 32). Watch it in
      W&B → project `notecheck-runs` (loss curves, mAP, GPU use, console log). If Colab drops: `--resume`.
- [ ] Run 2, phone-speed variant: `make train IMGSZ=480`.
- [ ] Run 3, paper's baseline: `make baselines` (YOLOv5 + YOLO11) — needed for the chi-square slide.
- [ ] `make export` → commit `mobile/assets/models/*` so B can test with the real model.

**B — app (spec: `mobile/README.md`):**
- [ ] Create the app with the official plugin, first with the plugin's built-in default model to prove the
      camera + on-device pipeline works and to get a baseline FPS on the demo phone.

  Claude Code prompt:
  > Read mobile/README.md and CLAUDE.md. Create the Flutter app in mobile/ using the latest `ultralytics_yolo`
  > plugin — first fetch its current pub.dev docs and example app, because the API changes between versions.
  > One screen: YOLOView live camera with native overlays, a denomination dropdown and Front/Back toggle driven by
  > assets/models/models.json (use switchModel, don't restart the camera), a verdict banner, and an FPS/ms line.
  > Start with the plugin's default official model so we can measure speed before our model is ready.
  > Port pipeline/common.py::note_verdict to lib/verdict.dart with unit tests using the same cases as
  > tests/test_pipeline_synthetic.py. Keep it minimal, no extra features.

- [ ] `make app-run` on the phone; record default-model FPS in `docs/speed.md`.

## Phase 3 — Evaluation + app on the real model (Dec 6 – Dec 8)

- [ ] **A:** `make eval BASELINE=1` and `make figures` → results table also logged to W&B. Then in Claude Code
      `/results-report` → `docs/results_rs1000.md` (ours vs paper: recall 0.82 / 0.986, chi-square 28.99).
- [ ] **B:** swap in our exported models; run `/speed-check`. Target **≥ 10 FPS in release mode**; if below,
      follow the ladder (480 → int8 → detection-only → every 2nd frame). A produces the variant models on Colab.
- [ ] **Both:** pick the final model = best accuracy that still meets the speed target. Write why in `docs/`.

## Phase 4 — Real-world testing (Dec 9 – Dec 11)

- [ ] **B:** test on real genuine Rs 1000 notes (both sides, different lights/backgrounds). Record hits/misses.
- [ ] **A:** test fake detection by pointing the phone at **test-set fake images on a laptop screen**
      (do not photocopy or print banknotes). Note that screen glare makes this harder than real use.
- [ ] **Both:** fix the top 1–2 problems only (e.g. verdict threshold in `config/features.json`, guide text).
- [ ] **B:** `make app-apk`, install on both phones; record a 30-s screen video as a demo backup.

## Phase 5 — Report, slides, submission (Dec 12 – Dec 14)

- [ ] Report: problem → paper method → our replication → our additions (annotation propagation, verdict rule,
      on-device app) → results vs paper → speed vs accuracy → limitations. Separate paper facts from our choices.
- [ ] Slides (40–45 min, split ~50/50): A = data, method, training, metrics; B = app, speed, live demo, limitations.
- [ ] ZIP: code (repo), `docs/`, final models, APK, slides, report, demo video. Rehearse once with a timer.

## Later (only if everything above is done)

- [ ] Rs 500: `/add-denomination rs500 <folder>` — needs your own photos (NepaliNote is Rs 1000 only).

---

## How the two of you work together

- **Daily:** start every Claude Code session with `/sync`. Work on a branch, open a small PR, other person reviews.
- **Data and runs** are never in git: Drive (`notecheck_work`) holds crops, datasets, checkpoints; W&B holds
  every training run's metrics, logs and `best.pt`. **Code, configs, annotation JSONs, exported phone models
  and docs** are in git.
- **One Colab at a time on the same run:** training writes to Drive. Agree in chat who is training what, and
  name runs clearly (`rs1000_front_yolov8n-seg-480`).
- **Issues:** one GitHub issue per unchecked box with an owner. Claude Code can create them:
  "create GitHub issues for every unchecked task in PLAN.md phases 1–3 with owner labels".

## Monitoring: why W&B, not Datadog
Datadog's free student account (GitHub Student Pack) is for monitoring servers and services. It has no
built-in view of YOLO training. W&B is built into Ultralytics: one setting gives live loss and mAP curves,
the console log, GPU use, sample predictions, saved weights and run comparison, all shared with your teammate.
It also sends email or Slack alerts when a run ends or crashes. The phone app runs offline, so there are no
server logs to monitor. Its speed is tracked in `docs/speed.md`.

## Risks
| Risk | Mitigation |
|---|---|
| Colab disconnects mid-training | Drive storage + `save_period=10` + `--resume`; W&B shows where it stopped |
| Auto-annotation wrong on some notes | `/check-annotations`, add another reference note, review flagged ones only |
| Phone too slow | speed ladder; measure in release mode only |
| Plugin API changed | Claude reads the current plugin docs before coding (in the prompt) |
| Fakes only from the dataset | say so in limitations; test on screen images, never print banknotes |
| Demo fails on the day | APK installed on both phones + recorded video backup |
