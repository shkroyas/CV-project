# One command per stage. Other notes: DENOM=rs500 SRC=/path make prepare …
DENOM ?= rs1000
SRC   ?=
IMGSZ ?= 640
EPOCHS ?= 50
ESUF   = $(if $(filter-out 50,$(EPOCHS)),-e$(EPOCHS),)
PY    ?= $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python3)

# Laptop settings: .env (git-ignored, see .env.example) is loaded automatically.
# A filled value in .env wins; a blank one falls back to the shell; still blank -> not exported.
ENV_VARS := HF_TOKEN WANDB_API_KEY WANDB_ENTITY NEPALINOTE_WORK
$(foreach v,$(ENV_VARS),$(eval _shell_$(v) := $$(value $(v))))
-include .env
$(foreach v,$(ENV_VARS),$(if $(strip $($(v))),,$(eval $(v) := $$(_shell_$(v)))))
$(foreach v,$(ENV_VARS),$(if $(strip $($(v))),$(eval export $(v)),$(eval unexport $(v))))
SRCARG = $(if $(SRC),--src $(SRC),)

.PHONY: scenes scenes-eval train-scene train-strong env denom-data denom-train denom-eval denom-export api-run api-docker train-robust robustness save-annotations restore-annotations help install prepare crop annotate-init propagate dataset data train baselines eval figures export export-int8 test app-get app-run app-apk

help:            ## list targets
	@grep -E '^[a-z0-9-]+:.*##' $(firstword $(MAKEFILE_LIST)) | sed 's/:.*##/\t/'

env:             ## show python, work dir and which secrets are set (values hidden)
	@echo "PY: $(PY)"
	@echo "NEPALINOTE_WORK: $(if $(strip $(NEPALINOTE_WORK)),$(NEPALINOTE_WORK),(unset: pipeline uses work/))"
	@$(foreach v,HF_TOKEN WANDB_API_KEY WANDB_ENTITY,echo "$(v): $(if $(strip $($(v))),set,missing)";)

install:         ## python deps (Colab / laptop)
	$(PY) -m pip install -r requirements.txt

prepare:         ## 1 download + inventory + split
	cd pipeline && $(PY) s01_prepare.py --denom $(DENOM) $(SRCARG)
crop:            ## 2 Algorithm 1 auto-crop
	cd pipeline && $(PY) s02_autocrop.py --denom $(DENOM)
annotate-init:   ## 3a pick reference notes + VIA project
	cd pipeline && $(PY) s03_annotate.py init --denom $(DENOM)
propagate:       ## 3b propagate polygons to all notes
	cd pipeline && $(PY) s03_annotate.py propagate --denom $(DENOM)
dataset:         ## 4 VIA -> YOLO-seg datasets (front/back)
	cd pipeline && $(PY) s04_build_yolo.py --denom $(DENOM)
data: prepare crop annotate-init  ## steps 1-3a in one go

train:           ## 5 YOLOv8n-seg front + back (GPU; logs to W&B if logged in)
	cd pipeline && $(PY) s05_train.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS)
baselines:       ## 5b YOLOv5 (paper baseline) + YOLO11 comparison
	cd pipeline && $(PY) s05_train.py --denom $(DENOM) --arch yolov5nu.pt --epochs $(EPOCHS) && $(PY) s05_train.py --denom $(DENOM) --arch yolo11n-seg.pt --epochs $(EPOCHS)
train-robust:    ## 5c ours: stronger phone-photo augmentation (own run folder ...-robust); use with EPOCHS=100
	cd pipeline && $(PY) s05_train.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS) --aug robust
scenes:          ## 10 ours: phone-like scenes (BG_TRAIN=dir BG_TEST=dir) + cropped/scene mixed data.yaml
	cd pipeline && $(PY) s10_scenes.py --denom $(DENOM) --bg-train $(BG_TRAIN) --bg-test $(BG_TEST)
scenes-eval:     ## 10 ours: note accuracy on cropped vs phone-like test, paper-setup e100 and scene runs
	cd pipeline && $(PY) s10_scenes.py --denom $(DENOM) --eval $(foreach s,front back,$(DENOM)_$(s)_yolov8n-seg$(ESUF) $(DENOM)_$(s)_yolov8n-seg$(ESUF)-scene $(DENOM)_$(s)_yolov8n-seg$(ESUF)-strong)
train-scene:     ## 5d ours: train on cropped + phone-like scenes (own run folder ...-scene); use with EPOCHS=100
	cd pipeline && $(PY) s05_train.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS) --aug scene
train-strong:    ## 5e ours: scenes + heavy colour/light/grey augmentation (run ...-strong); EPOCHS=100
	cd pipeline && $(PY) s05_train.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS) --aug strong
robustness:      ## 9 ours: note accuracy under blur/dark/bright/noise/JPEG/tilt for every trained run
	cd pipeline && $(PY) s09_robustness.py --denom $(DENOM)
denom-data:      ## D1 ours: denomination dataset from the Roboflow export (DENOM_SRC=... to override)
	cd pipeline && $(PY) d01_denom_prepare.py
denom-train:     ## D2 ours: train + evaluate the YOLO11n-cls denomination classifier (BATCH=256 on an L4)
	cd pipeline && $(PY) d02_denom_train.py $(if $(BATCH),--batch $(BATCH),)
denom-eval:      ## D2 ours: evaluate the denomination classifier only
	cd pipeline && $(PY) d02_denom_train.py --eval-only
denom-export:    ## D3 ours: classifier -> mobile/assets/models/denom_cls.tflite + "classifier" in models.json
	cd pipeline && $(PY) d03_denom_export.py

api-run:         ## NoteCheck API on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn api.app:app_from_env --factory --host 0.0.0.0 --port 8000
api-docker:      ## build + run the API in Docker (mounts the work folder for the models)
	docker build -t notecheck-api -f api/Dockerfile . && docker run -p 8000:8000 -v "$${NEPALINOTE_WORK:-$(CURDIR)/work}:/work" -e NEPALINOTE_WORK=/work notecheck-api
eval:            ## 6 metrics + note verdicts (+ chi-square if YOLOv5 baseline exists) -> W&B
	cd pipeline && $(PY) s06_evaluate.py --denom $(DENOM) --wandb $(if $(BASELINE),$(foreach s,front back,--compare $(DENOM)_$(s)_yolov8n-seg$(ESUF) $(DENOM)_$(s)_yolov5nu$(ESUF)),)
figures:         ## result images for slides
	cd pipeline && $(PY) s08_visualize.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS)
export:          ## 7 LiteRT model -> mobile/assets/models + models.json (AUG=scene for the scene runs)
	cd pipeline && $(PY) s07_export.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS) $(if $(AUG),--aug $(AUG),)
export-int8:     ## 7b int8 TFLite (faster on older phones)
	cd pipeline && $(PY) s07_export.py --denom $(DENOM) --imgsz $(IMGSZ) --epochs $(EPOCHS) --format tflite --int8

test:            ## pipeline tests (no GPU / internet needed)
	$(PY) tests/test_make_env.py
	$(PY) tests/test_train_paths.py
	$(PY) tests/test_robustness.py
	$(PY) tests/test_scenes.py
	$(PY) tests/test_denom.py
	$(PY) tests/test_api.py
	$(PY) tests/test_pipeline_synthetic.py

app-get:         ## Flutter deps
	cd mobile && flutter pub get
app-run:         ## run on a USB-connected phone (release mode = real speed)
	cd mobile && flutter run --release
app-apk:         ## build an installable APK
	cd mobile && flutter build apk --release && echo "-> mobile/build/app/outputs/flutter-apk/app-release.apk"

save-annotations:  ## copy VIA annotation JSONs from Drive into git (annotations/)
	@for s in front back; do mkdir -p annotations/$(DENOM)/$$s; \
	  for f in reference_annotated.json review_done.json; do \
	    src="$${NEPALINOTE_WORK:-work}/$(DENOM)/annotate/$$s/$$f"; [ -f "$$src" ] && cp "$$src" annotations/$(DENOM)/$$s/ && echo "saved $$s/$$f"; true; done; done
restore-annotations:  ## copy committed annotations back into the work folder
	@for s in front back; do d="$${NEPALINOTE_WORK:-work}/$(DENOM)/annotate/$$s"; mkdir -p "$$d"; \
	  cp annotations/$(DENOM)/$$s/*.json "$$d"/ 2>/dev/null && echo "restored $$s"; true; done
