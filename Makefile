.PHONY: setup data assemble train app-data app test synthetic docker all

setup:      ## install the package with every extra
	pip install -e ".[pipeline,app,dev]"

data:       ## download AWV counts and context data (several GB)
	python -m bikecast.download

assemble:   ## build data/processed/*.parquet (weather API calls are cached)
	python -m bikecast.assemble

train:      ## tune, train and evaluate the models, write reports/
	python -m bikecast.train

app-data:   ## small lookup tables for the app
	python -m bikecast.app_data

all: data assemble train app-data

app:        ## run the app on http://localhost:8000
	shiny run app/app.py --port 8000

synthetic:  ## fake data with the real schema, for a quick try without downloads
	python -m bikecast.synthetic && python -m bikecast.train --quick && python -m bikecast.app_data

test:
	ruff check src app tests
	pytest -q

docker:
	docker build -t flanders-bike-traffic .
	docker run --rm -p 8000:8000 flanders-bike-traffic
