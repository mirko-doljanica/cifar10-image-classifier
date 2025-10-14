.PHONY: setup train app

setup:
	pip install -r requirements.txt

train:
	python src/train.py

app:
	streamlit run app/streamlit_app.py