# llm-project

**A compact, extensible LLM project scaffold** designed for quick experimentation, evaluation, and demonstration.

## Highlights
- Lightweight dataset utilities (JSONL)
- Mock LLM wrapper for safe offline demos and tests
- Training / evaluation stubs that are easy to replace with real frameworks (Hugging Face, OpenAI, etc.)
- Streamlit demo app and a Jupyter notebook for exploration
- CI, tests, and Docker support for reproducibility

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m llm_project.main
```

## Author
Lakshay Naresh Ramchandani


## Model
This project uses the Hugging Face `transformers` pipeline by default (sentiment-analysis using `distilbert-base-uncased-finetuned-sst-2-english`). Running the demo will download the model the first time you run it. If you prefer not to download models, the code includes a small heuristic fallback.
