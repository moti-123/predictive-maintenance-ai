# Predictive Maintenance AI — Advanced Industrial ML Project
Predicts machine failure from sensor readings (AI4I 2020 dataset).

## Run locally
    pip install -r requirements.txt
    python train.py
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000 (API docs at /docs).

## LLM
Create a key at console.groq.com and set the GROQ_API_KEY environment variable.
Without it the app shows a simple rule-based explanation. Never commit the key.

## Deploy (Render)
1. Push this folder to GitHub.
2. Render > New > Web Service > choose the repo (it detects the Dockerfile).
3. Add GROQ_API_KEY under Environment, then deploy.
