import json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)
from features import build

df = pd.read_csv("data/ai4i2020.csv")
# TWF/HDF/PWF/OSF/RNF describe the failure itself: using them is data leakage.
X, y = build(df), df["Machine failure"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=42)

models = {
    "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                            class_weight="balanced", random_state=42),
    "gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.05, random_state=42),
    "neural_net": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=800, random_state=42)),
}
results = {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_va)[:, 1]
    prec, rec, thr = precision_recall_curve(y_va, p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    results[name] = {"val_pr_auc": average_precision_score(y_va, p),
                     "threshold": float(thr[f1.argmax()])}

best = max(results, key=lambda n: results[n]["val_pr_auc"])  # chosen on validation only
for name, m in models.items():
    p = m.predict_proba(X_te)[:, 1]
    pred = p >= results[name]["threshold"]
    results[name].update(test_pr_auc=average_precision_score(y_te, p),
                         precision=precision_score(y_te, pred),
                         recall=recall_score(y_te, pred), f1=f1_score(y_te, pred))
print(pd.DataFrame(results).T.round(3), "\nBest:", best)
joblib.dump({"model": models[best], "name": best, "threshold": results[best]["threshold"],
             "medians": X_tr[y_tr == 0].median().to_dict()}, "app/model.joblib", compress=3)
json.dump(results, open("app/metrics.json", "w"), indent=2)
