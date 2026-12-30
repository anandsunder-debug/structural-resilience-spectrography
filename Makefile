.PHONY: test app

test:
	python -m pytest

app:
	streamlit run dashboard/app.py
