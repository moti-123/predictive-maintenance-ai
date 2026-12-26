import os, sys
from pathlib import Path
from typing import Literal
import httpx, joblib, pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent))
from features import build

B = joblib.load(HERE / "model.joblib")
app = FastAPI(title="Predictive Maintenance AI — Advanced Industrial ML Project")

class Reading(BaseModel):
    type: Literal["L", "M", "H"]
    air_temp: float = Field(ge=290, le=310)
    process_temp: float = Field(ge=300, le=320)
    rpm: float = Field(ge=1000, le=3000)
    torque: float = Field(ge=0, le=90)
    wear: float = Field(ge=0, le=300)

def analyse(r: Reading):
    X = build(pd.DataFrame([{
        "Type": r.type, "Air temperature [K]": r.air_temp,
        "Process temperature [K]": r.process_temp, "Rotational speed [rpm]": r.rpm,
        "Torque [Nm]": r.torque, "Tool wear [min]": r.wear}])).astype(float)
    p = float(B["model"].predict_proba(X)[0, 1])
    # Risk drop when one feature is set to a typical healthy value
    effects = {}
    for c in X.columns:
        alt = X.copy()
        alt[c] = B["medians"][c]
        effects[c] = p - float(B["model"].predict_proba(alt)[0, 1])
    factors = [k for k, v in sorted(effects.items(), key=lambda kv: -kv[1]) if v > 0.02][:3]
    return {"probability": round(p, 3), "failure_risk": bool(p >= B["threshold"]),
            "factors": factors, "model": B["name"]}

@app.post("/predict")
def predict(r: Reading):
    return analyse(r)

@app.post("/explain")
def explain(r: Reading):
    res = analyse(r)
    fallback = (f"Failure probability {res['probability']:.0%}. Main factors: "
                f"{', '.join(res['factors']) or 'none stand out'}.")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return {**res, "explanation": fallback, "source": "rules"}
    prompt = (f"Machine reading: {r.model_dump()}. Model result: {res}. "
              "Wear is in minutes; the dataset range is about 0 to 250. "
              "In under 80 words of plain text without markdown, explain the model result. "
              "Do not invent limits or faults. Suggest checks only for the listed factors; "
              "if there are none, say routine monitoring is enough.")
    try:
        out = httpx.post("https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"}, timeout=30,
            json={"model": os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
                  "reasoning_effort": "low",
                  "messages": [{"role": "user", "content": prompt}]})
        out.raise_for_status()
        return {**res, "explanation": out.json()["choices"][0]["message"]["content"], "source": "llm"}
    except (httpx.HTTPError, KeyError, ValueError):
        return {**res, "explanation": fallback, "source": "rules"}

@app.get("/")
def home():
    return FileResponse(HERE / "index.html")