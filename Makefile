.PHONY: install run cli test benchmark clean

install:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

run:
	.venv/bin/streamlit run src/presentation/app.py

cli:
	PYTHONPATH=. .venv/bin/python -m src.presentation.cli

test:
	PYTHONPATH=. .venv/bin/pytest --cov=src --cov-report=term-missing

benchmark:
	MPLCONFIGDIR=/tmp/mpl PYTHONPATH=. .venv/bin/python evaluation/benchmark.py

clean:
	rm -rf .pytest_cache .coverage htmlcov hotel_booking.db
