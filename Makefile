.PHONY: sample train-sample train test api ui up
sample:        ## синтетичні дані для швидкої перевірки
	python scripts/make_sample_data.py
train-sample:
	python -m demand.train --data-dir data/sample --folds 2 --prophet-series 2
train:         ## реальні дані Kaggle у data/favorita
	python -m demand.train --data-dir data/favorita
test:
	python -m pytest -q tests
api:
	python -m api.app
ui:
	streamlit run ui/streamlit_app.py
up:
	docker compose up --build
