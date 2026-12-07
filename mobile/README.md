# NoteCheck mobile app — specification (built in Phase 2 with Claude Code)

A deliberately simple Flutter app on the official Ultralytics plugin (`ultralytics_yolo`).
Inference runs **on the phone** (LiteRT, GPU delegate with CPU fallback): no server, no network, so it stays near real-time.

## Status and next steps for B (Neo) — as of Dec 7

The models are done and committed: `assets/models/rs1000_{front,back}.tflite` + `models.json`
(YOLOv8n-seg, 640 px, 100 epochs, LiteRT, ~14 MB each). On the test set: front 40/40 notes, back 40/40
(`docs/results_rs1000.md`). The Flutter app itself does not exist yet. To finish it:

1. **Setup:** `git pull`, Flutter + Android SDK, `flutter doctor` green, phone in USB-debugging mode.
2. **Build the app** in Claude Code (prompt below). It fetches the current `ultralytics_yolo` docs first,
   because the plugin's API changes between versions. Check it loads our LiteRT files and reads `models.json`.
3. **Verdict:** `lib/verdict.dart` = port of `pipeline/common.py::note_verdict`, unit-tested with the same cases
   as `tests/test_pipeline_synthetic.py` (`flutter test`). Thresholds come from `models.json` → `decision`.
4. **Speed:** `make app-run` (release mode), then `/speed-check`. Write FPS/ms per phone in `docs/speed.md`.
5. **Real-world test (Phase 4):** genuine notes in different light/backgrounds; A tests fakes by pointing the
   phone at test-set fake images on a laptop screen (never print or photocopy notes).
6. `make app-apk`, install on both phones, record a 30-s screen video as demo backup. Small PRs into `main`.

Claude Code prompt:
> Read CLAUDE.md, PLAN.md and mobile/README.md. Create the Flutter app in mobile/ using the latest
> `ultralytics_yolo` plugin — first fetch its current pub.dev docs and example app. One screen: YOLOView live
> camera with native overlays, a denomination dropdown and Front/Back toggle driven by assets/models/models.json
> (use switchModel, don't restart the camera), a verdict banner, and an FPS/ms line. Use our models in
> assets/models/. Port pipeline/common.py::note_verdict to lib/verdict.dart with unit tests using the same cases
> as tests/test_pipeline_synthetic.py. Keep it minimal, no extra features.

## Screens
One screen only.

```
┌──────────────────────────────┐
│ [Rs 1000 ▾]   [Front|Back]   │  ← denomination + side (switchModel, no camera restart)
│                              │
│      live camera (YOLOView)  │  ← plugin's native overlays: masks/boxes + labels
│                              │
│ ┌──────────────────────────┐ │
│ │ GENUINE   5/7 features   │ │  ← verdict banner (green / red / amber "Hold steady")
│ └──────────────────────────┘ │
│  14 FPS · 62 ms              │  ← measured from onResult timestamps
└──────────────────────────────┘
```

## Behaviour
- Reads `assets/models/models.json` (written by `pipeline/s07_export.py`) to list denominations and sides.
  Adding Rs 500 = new files in `assets/models/` + rebuild. No Dart changes.
- Verdict = port of `pipeline/common.py::note_verdict` to `lib/verdict.dart` (same thresholds from models.json),
  then a majority vote over the last 5 frames. Unit test with the same three cases as the Python tests.
- Class names come from the model metadata: `<feature>_genuine` / `<feature>_fake`.
- Disclaimer line at the bottom: student prototype, not an official check.

## Speed budget ("almost real-time")
Target **≥ 10 FPS (≤ 100 ms/frame)** on the slowest phone either of you will demo on, in `flutter run --release`
(debug mode is several times slower — never measure speed in debug).

If it is too slow, try these in order and re-measure after each:
1. `make export-int8 EPOCHS=100` (int8 TFLite; check the plugin version still loads `.tflite`).
2. Throttle inference to every 2nd frame (the plugin has frame-rate / streaming controls).
3. Use a detection model instead of segmentation (train `--arch yolov8n.pt`, boxes only).
4. Last resort: 480 px. **Measured on Dec 7: the 480 px front model called 13 of 20 genuine notes fake**, so it
   needs re-checking on real notes before use.

Record FPS for each option in `docs/speed.md`; it is a nice slide.
