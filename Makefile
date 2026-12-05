# On Windows run with `mingw32-make <target>`; on Linux/Kaggle plain `make <target>`.
ifeq ($(OS),Windows_NT)
PYTHON ?= .venv/python.exe
else
PYTHON ?= .venv/bin/python
endif

.PHONY: setup test synth eval-synth download-meteosat-dry download-meteosat download-static preprocess gif eval-pilot download-env download-rain train eval demo case-gifs ci paper

setup:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

synth:
	$(PYTHON) -m ctc.data.synthetic --config configs/data/synthetic.yaml --out data/synthetic

eval-synth:
	$(PYTHON) -m ctc.eval.run_eval --model persistence,optflow --data synthetic --split test

# ---- Milestone 1: Meteosat IODC (pilot week by default; override START/END/MODE) ----
START ?= 2025-07-01
END ?= 2025-07-07
MODE ?= native
SUFFIX ?= _pilot

download-meteosat-dry:
	$(PYTHON) scripts/download_meteosat.py --start $(START) --end $(END) --dry-run

download-meteosat:
	$(PYTHON) scripts/download_meteosat.py --start $(START) --end $(END) --mode $(MODE)

download-static:
	$(PYTHON) scripts/download_static.py

preprocess:
	$(PYTHON) scripts/preprocess.py --start $(START) --end $(END) --suffix $(SUFFIX)

gif:
	$(PYTHON) scripts/make_gif.py --store data/zarr/meteosat_iodc/2025-07$(SUFFIX).zarr --start "$(START) 00:00" --hours 24 --out results/pilot_$(START).gif

eval-pilot:
	$(PYTHON) -m ctc.eval.run_eval --model persistence,optflow --data meteosat_iodc --split val

# ---- Milestone 1b: ERA5 (CDSAPI_KEY/CDSAPI_URL) and IMERG (Earthdata ~/_netrc) ----
download-env:
	$(PYTHON) scripts/download_era5.py --all
download-rain:
	$(PYTHON) scripts/download_imerg.py --all
check-env:
	$(PYTHON) scripts/check_env_alignment.py --start 2025-07-01 --end 2025-07-07 --when "2025-07-01 10:00"
# ---- later milestones (not implemented yet) ----
train:
	$(PYTHON) -m ctc.train.loop --config $(or $(CONFIG),configs/train/unet_b2.yaml)
eval:
	$(PYTHON) -m ctc.eval.run_eval --model $(MODEL) --data $(DATA) --split val

demo:
	$(PYTHON) scripts/demo.py

case-gifs:
	$(PYTHON) scripts/case_study.py gif --npz $(CASES)

# ---- final report: CIs from the Test re-score (Kaggle session 3), then figures/tables -> PDF ----
ci:
	$(PYTHON) scripts/bootstrap_ci.py --results-glob "$(or $(RUNS),kaggle_runs/ci_run)/**/results/*_meteosat_iodc_test" --out docs/reports/ci_test
paper:
	$(PYTHON) scripts/build_paper.py
