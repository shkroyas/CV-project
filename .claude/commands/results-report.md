---
description: Turn evaluation outputs into report/slide-ready results
argument-hint: [denom, default rs1000]
---
Denomination: ${ARGUMENTS:-rs1000}

1. Read `$NEPALINOTE_WORK/reports/summary_<denom>.md` and every `reports/<run>.json`.
2. Write `docs/results_<denom>.md` with: a results table (box/mask mAP50, recall, fake-class recall,
   note-level accuracy and fake recall, uncertain rate), a direct comparison with the paper
   (recall front 0.82456 / back 0.9863; chi-square YOLOv5 vs YOLOv8 = 28.99), the chi-square result if present,
   the weakest classes (lowest recall), and 3–5 honest limitations (small test set, one denomination,
   unknown origin of the fake notes, image-only features). Mark clearly which numbers are ours and which are the paper's.
3. List the figure files in `$NEPALINOTE_WORK/figures/` and the Ultralytics plots
   (`notecheck-runs/<run>_test/confusion_matrix.png`, PR curves) and the W&B charts to use on slides.
4. Do not invent numbers: if a metric file is missing, say which command produces it.
