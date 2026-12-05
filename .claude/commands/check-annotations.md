---
description: Propagate polygons and visually QA the automatic annotations
argument-hint: [denom, default rs1000]
---
Denomination: ${ARGUMENTS:-rs1000}

1. Run `make propagate DENOM=<denom>`.
2. Open (Read) `$NEPALINOTE_WORK/<denom>/annotate/<side>/qa_<side>.jpg` for both sides and check that the
   polygons sit on the right security features. Read `alignment.csv` and list the notes marked REVIEW.
3. If more than ~15% of notes need review, suggest fixes in this order: add another reference note
   (`s03_annotate.py init --n-genuine 3 --n-fake 2`), lower `--min-inliers`, or check the crops from step 2.
4. Summarise: how many were auto-annotated, how many need review, and what I need to do in VIA.
