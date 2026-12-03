PY ?= python
ARGS ?=
N ?= 2000
SEEDS ?= 0,1,2
SANITY_RUN := runs/_sanity/resnet50_3ep

.PHONY: setup download generate-ldm generate-ddpm generate-stylegan2 audit clean-images manifest compress data \
        sanity-baseline sanity features train-baseline train-all train-probes evaluate metrics stats figures \
        analysis all

setup:
	uv sync

download:
	$(PY) -m hcsd.download --ffhq-shards $$(( ($(N) + 999) / 1000 ))

generate-ldm:
	$(PY) -m hcsd.generate --model ldm --n $(N)

generate-ddpm:
	$(PY) -m hcsd.generate --model ddpm --n $(N)

generate-stylegan2:
	bash scripts/generate_stylegan2.sh $(N)

audit:
	$(PY) -m hcsd.audit $(ARGS)

clean-images:
	$(PY) -m hcsd.preprocess n_per_source=$(N) $(ARGS)

manifest:
	$(PY) -m hcsd.manifest $(ARGS)

compress:
	$(PY) -m hcsd.compress $(ARGS)

data: audit clean-images manifest compress

sanity-baseline:
	$(PY) -m hcsd.train model=resnet50 aug=none model.epochs=3 run_dir=$(SANITY_RUN)
	$(PY) -m hcsd.evaluate run=$(SANITY_RUN) "variants=[png,q90,q70,q50,q30]" overwrite=true

sanity:
	$(PY) -m hcsd.sanity.run $(ARGS)

features:
	$(PY) -m hcsd.features backbone=clip_vitl14 $(ARGS)
	$(PY) -m hcsd.features backbone=dinov2_vitl14 $(ARGS)

train-baseline:
	$(PY) -m hcsd.train model=resnet50 aug=none seed=0
	$(PY) -m hcsd.train model=clip_probe aug=none seed=0

train-all:
	$(PY) -m hcsd.train --multirun model=resnet50 aug=none,jpeg_random,jpeg_noq40 seed=$(SEEDS)
	$(PY) -m hcsd.train --multirun model=resnet50 aug=jpeg_fixed aug.q=70,30 seed=0

train-probes:
	$(PY) -m hcsd.train --multirun model=clip_probe,dinov2_probe aug=none,jpeg_random,jpeg_noq40 seed=$(SEEDS)
	$(PY) -m hcsd.train --multirun model=clip_probe,dinov2_probe aug=jpeg_fixed aug.q=70,30 seed=0

evaluate:
	$(PY) -m hcsd.evaluate $(ARGS)

metrics:
	$(PY) -m hcsd.metrics $(ARGS)

stats:
	$(PY) -m hcsd.stats $(ARGS)

figures:
	$(PY) -m hcsd.plots $(ARGS)

analysis:
	$(PY) -m hcsd.features backbone=resnet_ckpt run=runs/resnet50/none/seed0
	$(PY) -m hcsd.analysis.probe_leace features=resnet_resnet50_none_seed0
	$(PY) -m hcsd.analysis.probe_leace features=clip_vitl14
	$(PY) -m hcsd.analysis.probe_leace features=dinov2_vitl14
	$(PY) -m hcsd.analysis.grid run=runs/resnet50/none/seed0
	$(PY) -m hcsd.analysis.grid run=runs/clip_probe/none/seed0
	$(PY) -m hcsd.analysis.decomposition

all: data sanity features train-all train-probes evaluate metrics stats figures analysis
