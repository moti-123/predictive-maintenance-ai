# Predictive Maintenance AI — Advanced Industrial ML Project

Predicts machine failure from sensor readings and explains the result in plain language.

**Live demo:** https://predictive-maintenance-ai-ro17.onrender.com/
(Free hosting: the first load may be slow.)

![App screenshot](docs/screenshot.png)

## Features
- Failure probability with a risk gauge
- LLM explanation (Groq), with a rule-based fallback
- FastAPI backend and Docker deployment

## Results (test set)
| Model | Precision | Recall | F1 |
|---|---|---|---|
| Gradient Boosting (selected) | 0.97 | 0.82 | 0.89 |
| Random Forest | 0.82 | 0.81 | 0.82 |
| Neural Network (MLP) | 0.83 | 0.71 | 0.76 |

## Tech stack
Python, Pandas, scikit-learn, FastAPI, HTML/CSS/JavaScript, Docker, Render

## Run locally
```
pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload
```
Set `GROQ_API_KEY` to enable LLM explanations.

## Limitations
The AI4I 2020 dataset is synthetic. LLM explanations can be wrong; the prediction comes from the ML model.

## Author
Moti Ram