# AlphaDecay: everything from raw ITCH files to figures.
PY      := .venv/bin/python
CXX     ?= c++
DAYS    := 2019-01-30 2019-03-27 2019-07-30 2019-08-30 2019-10-30 2019-12-30 2020-01-30
raw      = data/raw/$(shell echo $(1) | awk -F- '{print $$2$$3$$1}').NASDAQ_ITCH50.gz

.PHONY: all build venv data scan universe events grid validation test figures check clean-derived

all: build events grid validation figures

venv:
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements.txt

build: build/itch2events
build/itch2events: parser/itch2events.cpp
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -o $@ $< -lz

data:            ## download the 7 public ITCH sample days (~31 GB)
	scripts/download.sh data/raw

scan: build      ## per-stock activity on the selection day
	@mkdir -p data/scan
	./build/itch2events --scan $(call raw,2019-01-30) data/scan/2019-01-30.csv

universe:        ## run once; result is committed in config/
	$(PY) -m research.universe

events: build    ## rebuild books and write event records for the universe, all days
	@for d in $(DAYS); do \
	  mkdir -p data/events/$$d; \
	  echo "== $$d"; /usr/bin/time -p ./build/itch2events --events $(call raw,$$d) config/symbols.txt data/events/$$d; \
	done

grid:
	$(PY) -m research.dataset

validation:
	$(PY) -m research.evaluate --stage validation

test:            ## LOCKED: runs once
	$(PY) -m research.evaluate --stage test

figures:
	$(PY) -m research.figures

check: build
	$(PY) -m pytest -q tests
