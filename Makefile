
PKG := bikezones
PY  := python

.PHONY: help install legacy external data test inventory audit parking-sheet destinations network demand candidates choice capacity siting scenarios compare h6 fleet validate report figures maps slides site all

help:
	@echo "make install | legacy | external | data | test | inventory | audit | network | demand | candidates | choice | capacity | siting | scenarios | compare | h6 | fleet | validate | report | figures maps slides site | all"

install:
	pip install -e ".[all]"

legacy:          ## copy layers from the legacy repo at a pinned commit (default source, see docs/data.md)
	$(PY) -m $(PKG).data.legacy

external:        ## add inputs missing in the legacy repo (Zensus population, ...)
	$(PY) -m $(PKG).data.external

data: legacy external

test:
	pytest -q

inventory:       ## stage 1: inventory of legacy-repo layers
	$(PY) scripts/inventory_legacy.py

audit:           ## stage 1
	$(PY) -m $(PKG).features.audit

parking-sheet:   ## stage 1: sample sheet for the manual bike parking check (research/parking_check_sample.csv)
	$(PY) scripts/parking_check_sheet.py

network:         ## stage 2: H3 grid, graphs, LTS, travel times
	$(PY) -m $(PKG).features.network

destinations:    ## stage 3: destinations and job floor-area shares per H3 cell
	$(PY) -m $(PKG).features.destinations

demand: destinations   ## stage 3: Monte Carlo demand
	$(PY) -m $(PKG).models.demand

candidates:      ## stage 4: candidate zone locations (needs network, demand)
	$(PY) -m $(PKG).features.candidates

choice: candidates   ## stage 4: zone choice, pair coverage, cannibalisation
	$(PY) -m $(PKG).models.choice

capacity:        ## stage 5: zone capacity, fleet, rebalancing
	$(PY) -m $(PKG).models.capacity

siting:          ## stage 6: zones -> coverage curve per scenario (about 2 h each)
	$(PY) -m $(PKG).optimize.facility --scenario P50
	$(PY) -m $(PKG).optimize.facility --scenario P10
	$(PY) -m $(PKG).optimize.facility --scenario P90

scenarios:       ## stage 6 step 3: cross-evaluation, regret, robust core (needs the P10/P50/P90 curves)
	$(PY) -m $(PKG).optimize.scenarios

compare:         ## stage 6 step 4: greedy, point model (H2), zones at today's bike parking (H3); needs the curves
	$(PY) -m $(PKG).optimize.compare

h6:              ## stage 6 step 5: plans with and without the LTS candidate filter (H6)
	$(PY) -m $(PKG).optimize.h6

fleet:           ## stage 6 step 6: fleet and rebalancing on the plan zones, stage 6 figures (needs siting, scenarios, compare)
	$(PY) -m $(PKG).models.fleet

validate:        ## stage 7: one-at-a-time sensitivity, structural variants (about 1 h), external profile check
	$(PY) -m $(PKG).optimize.sensitivity
	$(PY) -m $(PKG).optimize.external_check
	$(PY) -m $(PKG).optimize.plausibility
	$(PY) -m $(PKG).optimize.figures --stage7

report:          ## key numbers -> README
	$(PY) scripts/key_numbers.py
	$(PY) scripts/readme_numbers.py

figures:
	$(PY) -m $(PKG).viz.figures
maps:
	$(PY) -m $(PKG).viz.export_maplibre
slides:
	$(PY) -m $(PKG).viz.slides
site:
	$(PY) scripts/build_site.py

all: data network demand choice capacity siting scenarios compare h6 fleet validate report figures maps slides site
