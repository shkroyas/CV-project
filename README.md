# NoteCheck — counterfeit Rs 1000 detection, on the phone

CV class project. Replicates **Giri et al. (2024)**, *Revolutionizing Currency Security: A YOLOv8-Based Approach
for Automated Detection of Counterfeit Nepali Banknotes* (JBES 1(6), DOI 10.61440/JBES.2024.v1.47) on the
**NepaliNote** dataset (CC BY 4.0), and runs the models live in a simple Flutter app.

**Start here: [`PLAN.md`](PLAN.md)** (phases, owners, Claude Code prompts) and [`CLAUDE.md`](CLAUDE.md) (project rules).

| | Paper | Here |
|---|---|---|
| Crop | Algorithm 1, NCC template match | same (`s02`), multi-scale + auto template |
| Labels | VGG Image Annotator | same; polygons on ~3 notes/side, **propagated by homography** (`s03`) |
| Model | YOLOv8n-seg, front + back, ~50 epochs, Colab T4 | same (`s05`) on Colab L4, + YOLOv5 / YOLO11 / 480 px |
| Metrics | recall front 0.82, back 0.986; chi-square v5 vs v8 | same (`s06`), + mAP and note-level verdict |
| Monitoring | – | Weights & Biases (live logs, alerts) |
| App | – | Flutter + Ultralytics plugin, on-device, target ≥ 10 FPS |

```bash
make help        # all steps
make test        # pipeline self-test, no GPU needed
```

**Where things run.** Training, evaluation and export run on Colab Pro (L4) via
[`notebooks/NoteCheck_Colab.ipynb`](notebooks/NoteCheck_Colab.ipynb); its first cell checks the GPU and the Secrets
`HF_TOKEN`, `WANDB_API_KEY`, `WANDB_ENTITY`, `GH_TOKEN`. Tests, VIA annotation and the app run on the laptop:
`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then `cp .env.example .env` and fill it in.
`make` uses `.venv` and loads `.env` by itself; `make env` shows what it picked up (secrets as set/missing only).

Claude Code commands: `/setup`, `/sync`, `/check-annotations`, `/results-report`, `/speed-check`, `/add-denomination`.

Dataset credit: NepaliNote (CC BY 4.0), Giri, Regmi, Yadav, Basnet, KC & Bhandari (2024).
The app is a student prototype, not an official counterfeit check.
