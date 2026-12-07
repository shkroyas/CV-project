# Results — Rs 1000

Run 1 = YOLOv8n-seg, one model per side, 50 epochs, 640 px, batch 32, Colab Pro L4 (2026-12-07).
Test set = NepaliNote's official Test folder: 40 notes per side (20 genuine, 20 fake).
Source files: `notecheck_work/reports/summary_rs1000.md` and `reports/rs1000_{front,back}_yolov8n-seg.json`
(from `make eval`). Paper = Giri et al. (2024); see `docs/paper_facts.md`.

## Our results vs the paper

| | Paper (Giri et al.) | **Ours** |
|---|---|---|
| Recall, front | 0.82456 | **0.879** (box recall, all classes) |
| Recall, back | 0.9863 | **1.000** |
| Box mAP50 front / back | only in a figure, no numbers | **0.998 / 1.000** |
| Mask mAP50 front / back | not stated | **0.998 / 1.000** |
| Mask mAP50-95 front / back | not stated | **0.722 / 0.796** |
| Chi-square YOLOv5 vs YOLOv8 | 28.99, p = 7.29e-08 (YOLOv5 found more fake regions) | front 1.43, p = 0.23 (not significant); back not defined (both 120/120) — see below |

The paper calls its number "true positive recall" without defining it further; we compare it with Ultralytics'
box recall over all classes. Training took about 2.7 min (front) and 2.6 min (back) on the L4.

## Detail (ours)

| run | box mAP50 | mask mAP50 | recall | fake-class recall | region fake recall | note acc | note fake recall | uncertain |
|---|---|---|---|---|---|---|---|---|
| front | 0.998 | 0.998 | 0.879 | 0.757 | 0.829 (116/140) | 0.925 | 0.850 | 0.000 |
| back | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 (120/120) | 1.000 | 1.000 | 0.000 |

Note-level verdicts (our rule in `pipeline/common.py::note_verdict`, not from the paper):

- Front: 20/20 genuine → GENUINE, 17/20 fake → FAKE, **3 fake notes → GENUINE**.
- Back: 20/20 genuine → GENUINE, 20/20 fake → FAKE.

**Weakest classes (front, recall):** `emboss_fake` 0.18, `security_thread_fake` 0.61, `denomination_numeral_fake`
0.85, `braille_mark_fake` 0.91. On fake notes the model often calls the emboss and the thread *genuine*; the fake
verdict then rests mainly on the watermark and the see-through register (see the grid figure, bottom row).
Back: every class has recall 1.0.

## All runs (2026-12-07, same data, test set of 40 notes per side)

Run 1 is the paper setup. Everything else is **our** addition. YOLOv5 is `yolov5nu` (nano, detection);
the paper used YOLOv5 *small*. Times are training time on the L4.

| run | side | recall | region fake recall | note acc | note errors | box mAP50-95 | mask mAP50-95 | time |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n-seg 640, 50 ep (paper setup) | front | 0.879 | 0.829 (116/140) | 0.925 | 3 fake → GENUINE | 0.915 | 0.722 | 2.7 min |
| | back | 1.000 | 1.000 | 1.000 | – | 0.928 | 0.796 | 2.6 min |
| **YOLOv8n-seg 640, 100 ep** | front | **0.983** | 0.921 (129/140) | **1.000** | – | **0.944** | 0.730 | 5.1 min |
| | back | 1.000 | 1.000 | 1.000 | – | 0.972 | 0.749 | 5.0 min |
| YOLOv8n-seg 480, 50 ep | front | 0.939 | 1.000 | **0.675** | **13 genuine → FAKE** | 0.878 | 0.631 | 2.0 min |
| | back | 1.000 | 1.000 | 1.000 | – | 0.918 | 0.836 | 2.0 min |
| YOLOv5nu (detection), 50 ep | front | 0.952 | 0.886 (124/140) | 1.000 | – | 0.904 | – | 2.0 min |
| | back | 1.000 | 1.000 | 1.000 | – | 0.940 | – | 2.0 min |
| YOLO11n-seg, 50 ep | front | 0.925 | 0.986 (138/140) | 0.900 | 4 genuine → FAKE | 0.879 | 0.755 | 3.0 min |
| | back | 1.000 | 1.000 | 1.000 | – | 0.903 | 0.793 | 2.7 min |

What this shows:

- **The back is solved by every model** (all 40 notes, all fake regions). It cannot separate the models, which
  matches the near-duplicate problem in the limitations.
- **The front separates them.** 100 epochs fixes run 1's weak spot: `emboss_fake` recall goes from 0.18 to 1.0 and
  all 40 notes are right. The curves in run 1 were still rising at epoch 50, so this is undertraining, not a
  data problem.
- **480 px hurts the front badly**: it calls 13 of 20 genuine notes fake (genuine-class recall drops; the small
  thread/emboss details are lost). So for the phone, 480 is not a safe speed fix; try int8 at 640 first.
- **Chi-square (paper's test, our numbers), fake regions found, YOLOv8 vs YOLOv5:**

| side | YOLOv8n-seg TP / FN | YOLOv5nu TP / FN | chi-square (Yates) |
|---|---|---|---|
| front | 116 / 24 | 124 / 16 | 1.43, p = 0.23 — no significant difference |
| back | 120 / 0 | 120 / 0 | not defined (both found every fake region) |

  The paper found YOLOv5 marking more regions as fake (51/0 vs 21/20, χ² = 28.99). We see the same direction on
  the front but the difference is small and not significant.

**Pick for the phone (to confirm on Dec 8):** YOLOv8n-seg 640, 100 epochs — best on every front metric.
Caveat: we chose it by looking at the test set (there is no separate hold-out), so its perfect score is optimistic.
Export: `make export EPOCHS=100`; speed is then measured on the phone in release mode.

## Robustness to phone photos (ours) — decision rule set before the run

Benchmark: `make robustness` (`pipeline/s09_robustness.py`) re-scores the 80 test notes with 8 fixed phone-photo
problems (blur, motion blur, dark, bright, noise, JPEG q20, 10° tilt, perspective). Candidate: `make train-robust
EPOCHS=100` (stronger brightness/saturation, ±10° rotation, shear, perspective, blur/noise/JPEG/grey via
Albumentations; hue unchanged). Compared with the current phone model (640 px, 100 epochs).

**Rule (written 2026-12-07, before seeing results):** the robust model replaces the phone model only if
(a) its clean test note accuracy is at least as high on both sides, and (b) its mean note accuracy over the
8 problems is higher. Otherwise we keep the current model and report the robustness table as a limitation.

Results: _pending — `make train-robust EPOCHS=100` then `make robustness`._

## Limitations (say these in the report)

1. **Test set overlaps training data.** 240 training images are near-duplicates of test images (dHash, step 1).
   The back-fake photos are almost identical to each other, and front notes in train and test carry serial
   numbers from the same short run (2032xx), so the test notes are probably not new notes. The back's perfect
   score is likely inflated by this. It is a property of the dataset; the paper does not mention it.
2. **Small test set:** 40 notes per side (20 fakes), possibly photographed from only a few physical counterfeit notes.
3. **One denomination** (Rs 1000) and one camera/setup; no real-world photos yet (Phase 4).
4. **Unknown origin of the fakes:** the dataset does not say how the counterfeit notes were made, so results may
   not carry over to other counterfeits.
5. **Image-only features:** emboss, raised ink, watermark and see-through register are meant to be felt or seen
   against light; a photo only shows their printed appearance (the paper says the same).
6. **Box labels:** features were labelled with rectangles and propagated by homography, so mask mAP50-95 is
   lower than box mAP50-95.

## Figures for slides (in `docs/figures/`)

| File | Shows |
|---|---|
| `grid_rs1000_front.jpg`, `grid_rs1000_back.jpg` | test notes with predicted regions and the note verdict |
| `confusion_front.png`, `confusion_back.png` | normalised confusion matrix on the test set |
| `mask_pr_front.png`, `mask_pr_back.png` | mask precision–recall curves on the test set |
| `train_curves_front.png`, `train_curves_back.png` | losses and val metrics per epoch (mAP50-95 still rising at epoch 50) |

All per-note figures are in `notecheck_work/figures/`. W&B: project `notecheck-runs` (runs
`rs1000_front_yolov8n-seg`, `rs1000_back_yolov8n-seg`, `eval-rs1000`) — use the val mAP50-95 and GPU charts.

Run-2 figures: `grid_rs1000_{front,back}_e100.jpg`, `confusion_{front,back}_e100.png`,
`train_curves_{front,back}_e100.png` (100-epoch run).

## Still to do

- `make export EPOCHS=100` and commit the models; Neo measures FPS with `/speed-check`.
- Optional, closer to the paper: baseline with YOLOv5 *small* (`yolov5su.pt`).
