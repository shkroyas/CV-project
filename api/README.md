# NoteCheck API (our extension — not part of the paper)

One small FastAPI service for both models:

| endpoint | what it does |
|---|---|
| `GET /health` | status |
| `POST /classify` (file) | which Nepali note: `denomination`, `confidence`, top 3 (YOLO11n-cls) |
| `POST /check?side=front\|back` (file) | Rs 1000 counterfeit check: feature detections + `GENUINE` / `FAKE` / `UNCERTAIN` |
| `POST /analyze` (file) | classify, then run the counterfeit check if that note has models (today: Rs 1000) |

The verdict is `pipeline/common.py::note_verdict`, the same rule as the app and the offline evaluation.
Uploads are decoded in memory (the client's filename is never used), JPG/PNG only, max 10 MB.
Interactive docs at `http://localhost:8000/docs`.

```bash
make api-run          # local, models from $NEPALINOTE_WORK/notecheck-runs/
make api-docker       # Docker, mounts the work folder at /work
curl -F file=@note.jpg http://localhost:8000/analyze
```

Model paths (override with env vars): `DENOM_MODEL` (default `notecheck-runs/denom_yolo11n-cls/weights/best.pt`),
`CHECK_MODEL_RS1000_FRONT` / `_BACK` (default the 640 px / 100-epoch runs). Weights are never committed.

Data and credit: denomination model trained on "money detection" (Roboflow Universe, CC BY 4.0,
https://universe.roboflow.com/nepali-currency/money-detection-n8ebh); counterfeit models on NepaliNote (CC BY 4.0).
API design inspired by the "Taka note detection API" project (no code reused; that repo has no licence).
Student prototype — not an official counterfeit check.
