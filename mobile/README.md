# NoteCheck mobile app — specification (built in Phase 2 with Claude Code)

A deliberately simple Flutter app on the official Ultralytics plugin (`ultralytics_yolo`).
Inference runs **on the phone** (LiteRT, GPU delegate with CPU fallback): no server, no network, so it stays near real-time.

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
1. Export at `IMGSZ=480` (then retrain at 480 for best accuracy at that size).
2. `make export-int8` (int8 TFLite).
3. Use a detection model instead of segmentation (`--arch yolov8n.pt`, boxes only).
4. Throttle inference to every 2nd frame (the plugin has frame-rate / streaming controls).

Record FPS for each option in `docs/speed.md`; it is a nice slide.
