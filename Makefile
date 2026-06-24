.PHONY: install data screen test backtest report clean

install:
	pip install -e ".[dev]"

data:
	python scripts/01_fetch_data.py

screen:
	python scripts/02_screen_pairs.py

test:
	pytest tests/ -v --cov=src/pairs_trading/stats --cov=src/pairs_trading/filters --cov-report=term-missing

backtest:
	python scripts/03_run_backtest.py

report:
	python scripts/05_generate_report.py

clean:
	rm -rf data/interim/*.parquet data/processed/* reports/figures/*.png
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
