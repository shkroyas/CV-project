# Denomination recognition (our extension, not part of the paper replication)

Giri et al. (2024) check only Rs 1000 notes and assume the user already knows the note's value. Everything on
this page is **our own addition**: the dataset, the classifier, its settings and the app flow. The paper's
results and our replication of them are in `results_rs1000.md` and `paper_facts.md`, and nothing here changes them.

## Data

"money detection" v1, Roboflow Universe (`money-detection-n8ebh`), **CC BY 4.0**, exported in `folder` format
(`train|valid|test/<class>/*.jpg`). The export's README credits workspace `ramjmsshiv-gmail-com`; we downloaded
it from the `nepali-currency` workspace page. Cite it in the report as a Roboflow Universe dataset, CC BY 4.0.

- 7 classes: `five ten twenty fifty hundred fivehundred thousand` (Rs 5 to Rs 1000). No fake notes.
- 18,595 images, all resized to 640×640 (stretched) and auto-contrast by Roboflow.
- Roboflow augmented train 3× (random horizontal / vertical flip): 15,701 train files come from 6,699 source
  photos. Valid (1,921) and test (973) are not augmented.
- Many photos are burst frames of the same note (e.g. hundreds of `IMG_20180717_*`). A file-name check finds no
  overlap between splits, but near-identical photos do cross them.

**Leakage guard** (`d01_denom_prepare.py`): every train image whose 256-bit dHash (also of its flipped
versions) is within 30 bits of any valid/test image is dropped from train. This removes 783 train images
(fifty 212, hundred 210, ten 180, twenty 153, thousand 18, fivehundred 10). We chose 30 by looking at the
matches: they are burst frames of the same note, and no two different classes match up to 30.

| class | train | val | test |
|---|---|---|---|
| five | 1644 | 191 | 94 |
| ten | 2352 | 300 | 144 |
| twenty | 2156 | 275 | 160 |
| fifty | 1812 | 258 | 132 |
| hundred | 2221 | 286 | 169 |
| fivehundred | 2386 | 305 | 129 |
| thousand | 2347 | 306 | 145 |

## Model (ours)

YOLO11n-cls, 224 px, 30 epochs, batch 64, seed 42, mild colour jitter (colour is the main cue between notes),
±15° rotation, random erasing 0.2. About 30 min on a 6 GB laptop GPU or a Colab L4.
`make denom-data denom-train` (`make denom-eval` re-evaluates). Results are added at the end of this page.

## Phone app flow (spec, for review)

One screen, one camera, one model at a time (the plugin runs one model per view; `switchModel` swaps it
without restarting the camera).

1. **Identify** (start). The classifier runs on every frame. A value counts once the same top-1 class with
   confidence ≥ 0.6 wins 4 of the last 5 frames (our thresholds, stored in `models.json`). The banner shows
   "Rs 500" and the app says "500 rupees" / "५०० रुपैयाँ" once for each new value.
2. **Rs 1000 → check.** When the value is Rs 1000, the app switches to the Rs 1000 front model and says
   "1000 rupees. Checking front side." From there it is today's app: front/back toggle, genuine/fake banner,
   voice and haptics from PR 14.
3. **Other notes.** The banner stays neutral (blue) with "Rs 500 · fake check only for Rs 1000", and the voice
   says this once. No genuine/fake verdict is shown for them.
4. **New note** button (large, TalkBack label) goes back to Identify. The app also goes back by itself after
   10 s in which the Rs 1000 model sees no security feature at all (note taken away).
5. No note in view: the classifier has no "no note" class, so it always guesses something. The confidence
   threshold and the 4-of-5 vote keep it on "Show a note" in most cases. This is a known limitation.

Which notes get a check comes from `models.json`: a denomination with front/back models is checked, the rest
are only named. Adding fake detection for Rs 500 later = train rs500 models, export, rebuild. No Dart changes.

Integration detail: in `ultralytics_yolo` 0.8.2 a classify model's results never reach `onResult` (the
Dart parser expects `classIndex`/`className`, Android sends `class`/`name`). The app therefore reads
`onStreamingData` and parses both shapes itself (`lib/stream_parse.dart`, unit-tested).

## Export

`make denom-export` writes `mobile/assets/models/denom_cls.tflite` and adds a `"classifier"` block to
`models.json`: the classes, a label and denomination key per class (from `config/features.json`) and the
thresholds above.

## Results (Colab L4, 21 Dec 2026)

W&B run `denom_yolo11n-cls` (project `notecheck-runs`). Trained in 13 min. Best val top-1 0.998.
**Test top-1 0.999 on 973 images** (one error: a Rs 100 read as Rs 50).

| class | test accuracy |
|---|---|
| five | 1.000 |
| ten | 1.000 |
| twenty | 1.000 |
| fifty | 1.000 |
| hundred | 0.994 |
| fivehundred | 1.000 |
| thousand | 1.000 |

Same test images with the s09 phone-photo corruptions:

| clean | blur | motion blur | dark | bright | noise | JPEG | tilt 10° | perspective |
|---|---|---|---|---|---|---|---|---|
| 0.999 | 0.996 | 0.990 | 0.995 | 0.997 | 0.998 | 1.000 | 1.000 | 1.000 |

**How to read this.** These numbers are on the dataset's own test split. Its photos come from the same capture
sessions, notes and backgrounds as the training photos, even after the leakage guard. So they show the model
separates the 7 notes in this dataset, not how well it works on a new phone in new light. The honest number for
the report is a phone test: show each note to the app (`flutter run --release`) and count correct names out of
N tries per note. The classifier also has no "no note" class (see the app flow above).

Phone model: `denom_cls.tflite`, LiteRT float32, 224 px, 6.2 MB.
The exported phone file itself, checked with `yolo val` on the same test split in Colab: **top-1 0.999**,
the same as the PyTorch model, so the conversion lost nothing. 2.3 ms per image on the Colab CPU (phone speed: measure in the app).
