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

## Note value first (ours, not in the paper; spec in `docs/denomination.md`)
- If `models.json` has a `"classifier"` block (from `make denom-export`), the app starts in **identify** mode with
  `denom_cls.tflite`: it names any note from Rs 5 to Rs 1000 on screen and by voice ("500 rupees").
- A value counts when one class with confidence ≥ `min_conf` wins `votes` of the last `window` frames (0.6, 4 of 5).
- A note with front/back models in `models.json` (today only Rs 1000) switches to the genuine/fake check by itself.
  **New note**, or 10 s with no security feature in view, goes back to identify. Other notes are only named.
- Without a classifier block the app behaves as before (denomination dropdown, check only).
- Results come through `onStreamingData` (`lib/stream_parse.dart`): in `ultralytics_yolo` 0.8.2 classify results
  never reach `onResult`. Logic is in `lib/denomination.dart`, tested in `test/denomination_test.dart`.

## Voice commands (ours, not in the paper)
- Big **Voice command** button: listens once (up to 6 s, stops after 2 s of silence) with the phone's own Google
  speech recogniser (`speech_to_text`), in the app's voice language (ne-NP or en-US). Offline once the phone has
  the language pack (Settings → Google → Voice → Offline speech recognition).
- Commands (English / Nepali): new note / नयाँ नोट, front / अगाडि, back / पछाडि, repeat / फेरि भन,
  Nepali / नेपाली, English / अंग्रेजी, voice off / आवाज बन्द, voice on / आवाज खोल.
  Keyword matching in `lib/commands.dart` (no AI), tested in `test/commands_test.dart`.
- Not Whisper: on-device Whisper tiny/base is weak at Nepali and adds 40–75 MB; the phone's recogniser adds ~0.

## How the app behaves now (after phone tests on 21 Dec 2026, ours)
- Starts idle and says "Say scan, or tap Scan, to find a note." Nothing is announced until asked.
- **Scan** (button, "scan", "what is this note", "खोज", "यो कुन नोट हो"): one result per scan:
  "This is a 50 rupee note." / "Multiple notes. Show one note at a time." / "No note." / "No note found." (8 s).
  A weak but consistent answer (>= 10 frames at conf >= 0.35) is named at the timeout.
- **Check** (button, "check", "जाँच") only for notes with front/back models (Rs 1000); starts on the side in
  `models.json` `start_side` (back: the more reliable model, `docs/phone_test.md`), with a note outline.
- FAKE must hold 3 s before it is said or shown, GENUINE 1 s; the banner shows only announced verdicts.
- Note-name phrases at most every 3 s (latest wins, no repeats); speech rate 0.4.
- Model files are named after their content (`denom_cls-<sha8>.tflite`): the plugin reuses its copy by file name.

## Speed budget ("almost real-time")
Target **≥ 10 FPS (≤ 100 ms/frame)** on the slowest phone either of you will demo on, in `flutter run --release`
(debug mode is several times slower — never measure speed in debug).

If it is too slow, try these in order and re-measure after each:
1. Export at `IMGSZ=480` (then retrain at 480 for best accuracy at that size).
2. `make export-int8` (int8 TFLite).
3. Use a detection model instead of segmentation (`--arch yolov8n.pt`, boxes only).
4. Throttle inference to every 2nd frame (the plugin has frame-rate / streaming controls).

Record FPS for each option in `docs/speed.md`; it is a nice slide.
