---
description: Make the phone app near real-time (measure, then apply the speed ladder)
---
Goal: ≥ 10 FPS (≤ 100 ms/frame) in `flutter run --release` on our slowest demo phone. Read `mobile/README.md` (speed budget).

1. Make sure the app shows FPS and ms/frame computed from `onResult` timestamps (rolling average over 30 frames).
   If not, add it as a small text line.
2. Ask me for the FPS numbers I see on each phone (you cannot see the phone), and record them in `docs/speed.md`
   with phone model, model file, imgsz, format.
3. If below target, take the next rung of the ladder (imgsz 480 → int8 → detection model → every 2nd frame):
   give me the exact `make` command to run on Colab to produce that model, then update `models.json` / assets.
4. Re-check accuracy for every faster variant with `make eval` so we can show the speed vs accuracy trade-off.
