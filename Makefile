IMAGE ?= yubi-bonds:1.0.0

.PHONY: run test local bench
run:            ## ONE COMMAND: build container and run the full pipeline on sample data
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

test:           ## automated suite (unit, edge-case, property, invariant, parity)
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE) pytest

local:          ## same as `run` without Docker (needs: pip install -r requirements.lock)
	python run.py

bench:          ## larger benchmark (50k bonds)
	python run.py bench --n 50000
