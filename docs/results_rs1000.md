# Results — Rs 1000, run 1 (paper setup)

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
| Chi-square YOLOv5 vs YOLOv8 | 28.99, p = 7.29e-08 | not run yet (`make baselines`, then `make eval BASELINE=1`) |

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

## Still to run

- 480 px variant for phone speed: `make train IMGSZ=480`.
- Baselines for the chi-square slide: `make baselines`, then `make eval BASELINE=1`
  (note: our baseline is `yolov5nu` nano; the paper used YOLOv5 small).
