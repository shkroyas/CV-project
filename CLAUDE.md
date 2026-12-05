# NoteCheck — counterfeit Nepali banknote detection (CV class project, 2 people)

Replication of Giri et al. (2024), "Revolutionizing Currency Security: A YOLOv8-Based Approach for Automated
Detection of Counterfeit Nepali Banknotes" (JBES 1(6), DOI 10.61440/JBES.2024.v1.47) on the NepaliNote
dataset (huggingface.co/datasets/rockerritesh/NepaliNote, CC BY 4.0, gated), plus a simple near-real-time
Flutter phone app. **The plan and who-does-what is in `PLAN.md` — read it first and tick boxes there.**

## Layout
- `config/features.json` — the ONLY place defining denominations, sides, security features, verdict thresholds.
  Classes are generated as `<feature>_genuine` / `<feature>_fake`.
- `pipeline/sNN_*.py` — numbered steps, each a CLI with `--denom`. Shared code: `pipeline/common.py`.
  Generated data lives in `$NEPALINOTE_WORK` (shared Google Drive folder; default `work/`, git-ignored).
- `notebooks/NoteCheck_Colab.ipynb` — GPU steps on Colab Pro (L4). Training logs → W&B project `notecheck-runs`.
- `mobile/` — Flutter app (spec in `mobile/README.md`), models in `mobile/assets/models/` from `s07_export.py`.
- `tests/test_pipeline_synthetic.py` — steps 1–4 on synthetic notes, runs anywhere in ~1 min.
- `docs/` — results, speed measurements, report and slide material.

## Commands
`make help`. Laptop (CPU): `make test`, `make data`, `make propagate dataset`, `make app-run`.
Colab (GPU): `make train`, `make eval`, `make figures`, `make export`. Another note: `DENOM=rs500 SRC=… make prepare`.

## Team rules
- Branch per task (`a/<topic>` or `b/<topic>`), small PRs into `main`, the other person reviews. Never commit
  to `main` directly; never force-push. Pull before starting work.
- Never commit data, weights or secrets: `work/`, `*.pt`, `.env`, API keys. Exported phone models in
  `mobile/assets/models/` ARE committed (small). VIA annotation JSONs are copied to `annotations/` and committed.
- Secrets live in Colab Secrets / local env vars: `HF_TOKEN`, `WANDB_API_KEY`, `WANDB_ENTITY`.
- The verdict rule exists in `pipeline/common.py::note_verdict` and `mobile/lib/verdict.dart`. Change both
  together and keep their unit tests using the same cases.
- No hard-coded feature/class lists in code; read config / models.json.
- Run `make test` after any pipeline change. Measure app speed only in `flutter run --release`.
- Be honest in the report: separate what the paper specified from our own choices (class naming, image size,
  batch size, verdict rule are ours — the paper doesn't specify them).
- Keep the app simple: one screen, no extra features unless PLAN.md lists them.
