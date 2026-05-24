# RealityCheck – AI‑Powered News Verification System

A multi‑component fake news detection platform using ML (BERT), Groq LLM, Google FactCheck API, web search, and heuristic analysis.

## Features
- Background RSS ingestion with trusted/misleading source override
- Real‑time user claim verification with 8‑verdict output
- Explainable results: confidence %, real/fake/uncertain probabilities
- Responsive dashboard (tabs, search, dark mode)

## Setup
1. Clone the repo
2. Create `.env` with `GROQ_API_KEY` and `GOOGLE_FACTCHECK_API_KEY`
3. Run `pip install -r requirements.txt`
4. Run `python app.py`

## Tech Stack
- Python Flask, SQLite, HuggingFace Transformers, Groq API, DuckDuckGo search