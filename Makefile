PY ?= python
ARGS ?=
# ResNet-50 training overrides, e.g. TRAIN_ARGS="model.loader_workers=16"
TRAIN_ARGS ?=
SEEDS ?= 0,1,2
PROCS ?= 4
# rclone remote of the Google account that owns the team folder, and that folder in its Drive
RCLONE_REMOTE ?= gdrive
DRIVE_DIR ?= project/hcsd

# Step 1 is the pilot (STAGE=pilot, the default), step 2 the full run (STAGE=full).
# Each stage writes data/<stage>/, runs/<stage>/ and results/<stage>/; data/raw/ is shared.
STAGE ?= pilot
ifeq ($(STAGE),full)
N ?= 10000
N_LDM ?= 3000
else
N ?= 2000
N_LDM ?= 2000
endif

S := stage=$(STAGE)
RUNS := runs/$(STAGE)
SANITY_RUN := $(RUNS)/_sanity/resnet50_3ep

.PHONY: setup pilot full pipeline download generate generate-ldm generate-ddpm generate-stylegan2 audit \
        clean-images manifest compress data sanity-baseline sanity features train-baseline train-all \
        train-probes evaluate metrics stats figures analysis export upload-features

setup:
	uv sync

pilot:
	$(MAKE) pipeline STAGE=pilot

full:
	$(MAKE) pipeline STAGE=full

pipeline: download generate data sanity-baseline sanity features train-all train-probes \
          evaluate metrics stats figures analysis

download:
	$(PY) -m hcsd.download --ffhq-shards $$(( ($(N) + 999) / 1000 ))

# StyleGAN2 is bound by PNG writing on the CPU, so it runs in the background next to DDPM and LDM.
generate:
	@mkdir -p logs
	bash scripts/generate_stylegan2.sh $(N) $(PROCS) > logs/generate_stylegan2_$(STAGE).log 2>&1 & sg=$$!; \
	echo "stylegan2 running in the background, log: logs/generate_stylegan2_$(STAGE).log"; \
	$(PY) -m hcsd.generate --model ddpm --n $(N) && $(PY) -m hcsd.generate --model ldm --n $(N_LDM); rc=$$?; \
	wait $$sg || { echo "stylegan2 failed, see logs/generate_stylegan2_$(STAGE).log"; exit 1; }; exit $$rc

generate-ldm:
	$(PY) -m hcsd.generate --model ldm --n $(N_LDM)

generate-ddpm:
	$(PY) -m hcsd.generate --model ddpm --n $(N)

generate-stylegan2:
	bash scripts/generate_stylegan2.sh $(N) $(PROCS)

audit:
	$(PY) -m hcsd.audit $(S) $(ARGS)

clean-images:
	$(PY) -m hcsd.preprocess $(S) n_per_source=$(N) $(ARGS)

manifest:
	$(PY) -m hcsd.manifest $(S) $(ARGS)

compress:
	$(PY) -m hcsd.compress $(S) $(ARGS)

data: audit clean-images manifest compress

sanity-baseline:
	$(PY) -m hcsd.train $(S) model=resnet50 aug=none model.epochs=3 run_dir=$(SANITY_RUN) $(TRAIN_ARGS)
	$(PY) -m hcsd.evaluate $(S) run=$(SANITY_RUN) "variants=[png,q90,q70,q50,q30]" overwrite=true $(ARGS)

sanity:
	$(PY) -m hcsd.sanity.run $(S) $(ARGS)

features:
	$(PY) -m hcsd.features $(S) backbone=clip_vitl14 $(ARGS)
	$(PY) -m hcsd.features $(S) backbone=dinov2_vitl14 $(ARGS)

train-baseline:
	$(PY) -m hcsd.train $(S) model=resnet50 aug=none seed=0 $(TRAIN_ARGS)
	$(PY) -m hcsd.train $(S) model=clip_probe aug=none seed=0

train-all:
	$(PY) -m hcsd.train --multirun $(S) model=resnet50 aug=none,jpeg_random,jpeg_noq40 seed=$(SEEDS) $(TRAIN_ARGS)
	$(PY) -m hcsd.train --multirun $(S) model=resnet50 aug=jpeg_fixed aug.q=70,30 seed=0 $(TRAIN_ARGS)

train-probes:
	$(PY) -m hcsd.train --multirun $(S) model=clip_probe,dinov2_probe aug=none,jpeg_random,jpeg_noq40 seed=$(SEEDS)
	$(PY) -m hcsd.train --multirun $(S) model=clip_probe,dinov2_probe aug=jpeg_fixed aug.q=70,30 seed=0

evaluate:
	$(PY) -m hcsd.evaluate $(S) $(ARGS)

metrics:
	$(PY) -m hcsd.metrics $(S) $(ARGS)

stats:
	$(PY) -m hcsd.stats $(S) $(ARGS)

figures:
	$(PY) -m hcsd.plots $(S) $(ARGS)

analysis:
	$(PY) -m hcsd.features $(S) backbone=resnet_ckpt run=$(RUNS)/resnet50/none/seed0 $(ARGS)
	$(PY) -m hcsd.analysis.probe_leace $(S) features=resnet_resnet50_none_seed0
	$(PY) -m hcsd.analysis.probe_leace $(S) features=clip_vitl14
	$(PY) -m hcsd.analysis.probe_leace $(S) features=dinov2_vitl14
	$(PY) -m hcsd.analysis.grid $(S) run=$(RUNS)/resnet50/none/seed0
	$(PY) -m hcsd.analysis.grid $(S) run=$(RUNS)/clip_probe/none/seed0
	$(PY) -m hcsd.analysis.decomposition $(S)
	$(PY) -m hcsd.analysis.generators $(S)

# Copies the manifest, scores, run configs, and results/<stage>/ into exports/<stage>/ and pushes
# them, so notebooks/colab_results.ipynb can rerun the analysis after scoring on Colab.
export:
	$(PY) -m hcsd.export $(S) $(ARGS)
	git add exports/$(STAGE)
	@if git diff --cached --quiet -- exports/$(STAGE); then echo "exports/$(STAGE) has not changed, nothing to push"; \
	else git commit -m "G5 export $(STAGE) results" -- exports/$(STAGE) && git pull --rebase --autostash && git push; fi

# Copies data/<stage>/features to the same path under DRIVE_DIR, where notebooks/colab_results.ipynb
# reads it directly; rclone check then compares every file with its MD5 on Drive.
upload-features:
	@command -v rclone > /dev/null || { echo "rclone not found; see 'Feature caches on Drive' in docs/evaluation.md"; exit 1; }
	@test -d data/$(STAGE)/features || { echo "data/$(STAGE)/features not found: run make features and make analysis first"; exit 1; }
	rclone copy data/$(STAGE)/features $(RCLONE_REMOTE):$(DRIVE_DIR)/data/$(STAGE)/features \
		--transfers 8 --drive-chunk-size 64M --progress
	rclone check data/$(STAGE)/features $(RCLONE_REMOTE):$(DRIVE_DIR)/data/$(STAGE)/features --one-way
