# Phone test: does the app work on a real phone? (ours, not in the paper)

## Why this page exists

On 21 Dec 2026 the first build on a real phone (Oppo CPH2409, Android 14) showed that good test-set numbers did
not carry over to the live camera:

| what we saw on the phone | cause | fix |
|---|---|---|
| App closed at start (release build only) | R8 shrinking renamed WorkManager's Room database, created by reflection | `android/app/proguard-rules.pro` |
| After an update the app still ran the old note model | `ultralytics_yolo` 0.8.2 reuses its copy of an asset model by **file name** | export names the file after its content: `denom_cls-<sha8>.tflite` |
| Anything green (a phone cover) was named as a note | the note classifier had only note classes | class `none` (Imagenette photos) and `multiple` (collages) |
| Rs 1000 genuine/fake verdicts close to guessing | front/back models were trained **and tested** only on tightly cropped, upright notes (step 2); the app gives them the whole frame: smaller, tilted, upside down, with background | `s10_scenes.py`: phone-like scenes for training and an honest phone-like test; note outline in the app |
| Voice commands misheard | the phone's default recogniser is the small offline one inside Google TTS | set Voice input to Google; the app shows "Heard: …" |

So the 0.92–1.00 note accuracy in `results_rs1000.md` holds for **cropped** notes only. `make scenes-eval`
gives the number for phone-like frames, before and after training with scenes.

## Phone-like test scenes: before (Colab L4, 21 Dec 2026)

`make scenes-eval EPOCHS=100`: the same 40 test notes per side, once cropped (as in `results_rs1000.md`) and
3 phone-like scenes each (120 per side, backgrounds from Imagenette *val*, never used for training).
Cells: note accuracy (fake caught / genuine flagged fake / uncertain).

| run (paper setup, 100 epochs) | cropped test | phone-like test |
|---|---|---|
| rs1000_front_yolov8n-seg-e100 | 1.00 (1.00 / 0.00 / 0.00) | **0.37** (0.42 / 0.38 / 0.35) |
| rs1000_back_yolov8n-seg-e100 | 1.00 (1.00 / 0.00 / 0.00) | **0.22** (0.32 / 0.18 / 0.67) |

This matches what we saw on the phone: on phone-like frames the verdict is close to chance.

## After: trained on cropped notes + phone-like scenes (`make train-scene EPOCHS=100`)

Same test sets as above (test scenes use test notes and backgrounds never seen in training).

| run | cropped test | phone-like test |
|---|---|---|
| rs1000_front_yolov8n-seg-e100 (before) | 1.00 (1.00 / 0.00 / 0.00) | 0.37 (0.42 / 0.38 / 0.35) |
| **rs1000_front_yolov8n-seg-e100-scene** | 0.95 (1.00 / 0.10 / 0.00) | **0.70** (0.85 / 0.45 / 0.00) |
| rs1000_back_yolov8n-seg-e100 (before) | 1.00 (1.00 / 0.00 / 0.00) | 0.22 (0.32 / 0.18 / 0.67) |
| **rs1000_back_yolov8n-seg-e100-scene** | 1.00 (1.00 / 0.00 / 0.00) | **0.87** (0.83 / 0.10 / 0.00) |

Phone-like accuracy: front 0.37 → 0.70, back 0.22 → 0.87; no more "hold steady" on phone-like frames. The front
still calls 45 % of genuine notes fake in phone-like scenes, so **check the back** for a verdict, or use both
sides. The back model is the reliable one; this is also what `results_rs1000.md` found for the cropped notes.

## Protocol (do it the same way each time)

Release build (`flutter build apk --release`), phone 20 cm above the note, indoor light, plain table.

1. **No note** — empty table, hand, green phone cover, wallet, paper: 10 s each. Count frames/announcements that
   named a note (should be 0).
2. **Each note value** (Rs 5 … Rs 1000) that you have: 10 tries each (pick up, show, put down). Count correct names.
3. **Two notes at once**: 5 tries. Should say "multiple notes".
4. **Rs 1000 check**: genuine note, front and back, 10 tries each inside the outline, upright. Count GENUINE /
   FAKE / Hold steady. Repeat with the note upside down and tilted. For FAKE we only have screen images of the
   dataset's fakes (never print banknotes): show them on a laptop screen, 10 tries per side, and say so in the report.
5. **Voice**: each command 3 times in English and 3 times in Nepali; count correct actions.

Write the counts into the table below; this is the number for the report, not the dataset test sets.

| test | tries | correct | notes |
|---|---|---|---|
| no note (5 scenes) | | | |
| Rs 5 / 10 / 20 / 50 / 100 / 500 / 1000 named | | | |
| multiple notes | | | |
| Rs 1000 genuine, front | | | |
| Rs 1000 genuine, back | | | |
| Rs 1000 fake (screen), front | | | |
| Rs 1000 fake (screen), back | | | |
| voice commands EN / NE | | | |

**Limit we cannot fix with code:** NepaliNote has 200 fake photos per side, from a small number of counterfeit
notes. The genuine/fake check shows the method; it is not a reliable counterfeit detector.
