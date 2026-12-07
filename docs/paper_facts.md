# What the paper says vs what we chose

Source: Giri, Regmi, Yadav, Basnet, KC & Bhandari (2024), *Revolutionizing Currency Security: A YOLOv8-Based
Approach for Automated Detection of Counterfeit Nepali Banknotes*, Journal of Business and Econometrics Studies
1(6): 1–8, DOI 10.61440/JBES.2024.v1.47 (CC BY 4.0). Read from the publisher PDF on 2026-12-07.
Use this table in the report so paper facts and our choices stay separate.

## Paper facts (with where they are stated)

| Item | Paper | Where |
|---|---|---|
| Notes | Rs 1000 only, genuine and counterfeit, front and back photographed | Data Collection |
| Dataset size | "180 samples each of fake and real notes for training, with 20 samples reserved for testing" | Data Collection |
| Camera | iPhone 7, 4032×3024, f/1.7, 3.99 mm | Data Collection |
| Authenticity | verified by the Government of Nepal | Data Collection |
| Cropping | Algorithm 1: grayscale + normalized cross-correlation template match, crop at best match | Preprocessing |
| Annotation | VGG Image Annotator, annotations normalized to image size | Fig. 4, YOLOv8 section |
| Security features | Table 1 lists 9 checks: emboss (feel), raised ink, security thread (look), see-through register, watermark, braille "M", iridescent ink, security thread (tilt), emboss (tilt) | Table 1 |
| Features the model detects | "eight specific features" — which eight is **not stated**, nor which side has which | Limitation |
| Model | YOLOv8 **nano**, segmentation, one model for front and one for back | YOLOv8 section |
| Training | "After 50 iterations, both models converged" | YOLOv8 section |
| Augmentation | translation, scaling, shearing, perspective, mosaic, flipping, "and others" | YOLOv8 section |
| Hardware | Google Colab, T4 GPU, Ultralytics | Environmental Setup |
| Baseline | YOLOv5 **small**, same data and setup | YOLOv5 section |
| Results | recall front 0.82456 (abstract: 0.82), back 0.9863; YOLOv8 beats YOLOv5 on mAP50 and mAP50-95 (Fig. 8, no numbers in text) | YOLOv8 section, Fig. 8 |
| Statistical test | chi-square on 20 test images, 51 fake regions; v5: 51 TP / 0 FN, v8: 21 TP / 20 FN; χ² = 28.99, p = 7.29e-08, df = 1 | Statistical Analysis |
| Earlier attempt | ResNet50v2 / MobileNet classifiers, 90:10 split, overfit; SVC on ResNet features 0.6 accuracy | Model Selection |
| Limitations | image-only: texture, iridescent ink and see-through register are hard to judge from a photo | Limitation |

**Not stated in the paper:** image size, batch size, optimizer, learning rate, validation split for YOLO,
the exact class list, confidence threshold, how a note-level fake/genuine verdict is made, inference speed.

## Inconsistencies in the paper (mention briefly, don't over-claim)

- Dataset: "180 each … 20 reserved for testing" vs "90:10 split" (the 90:10 is from the earlier classifier attempt).
- Chi-square table: v8 row sums to 41, not the 51 fake regions stated.
- The interpretation says v5 is better at detecting fake regions; the conclusion says v8 is the better approach.
- Table 1 has 9 entries; the limitation says 8 features.

## Our choices (not from the paper)

| Item | Ours | Why |
|---|---|---|
| Dataset | public NepaliNote on Hugging Face (800 images, 4032×3024) | the paper's data as released |
| Classes | `<feature>_genuine` / `<feature>_fake`, feature list in `config/features.json` | paper doesn't list its classes |
| Feature list | front 7, back 5 (incl. `denomination_numeral`, not in Table 1) | from looking at the notes; to be agreed by A and B |
| Annotation | ~3 reference notes per side in VIA, propagated to the rest by homography | time; QA with `/check-annotations` |
| Image size / batch | 640 / 32 (L4); 480 variant for phone speed | not stated in paper |
| Hardware | Colab Pro L4 | available |
| YOLOv5 baseline | `yolov5nu` (nano, detection) in the Makefile — **paper used YOLOv5 small**; consider `yolov5su` to match | flagged 2026-12-07 |
| Extra comparison | YOLO11n-seg | newer architecture |
| Note verdict | rule in `pipeline/common.py::note_verdict` (conf 0.35, min 2 features, fake-ratio threshold 0.5, 5-frame smoothing; see `config/features.json`) | paper has none |
| Monitoring | Weights & Biases | ours |
| App | Flutter, on-device, target ≥10 FPS | paper only says "for use in a mobile application" |
