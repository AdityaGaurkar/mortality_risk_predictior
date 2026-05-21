import pickle
import numpy as np
import pandas as pd

NAME_MAP = {
    "SLD010H": "Sleep duration",
    "SLQ060":  "Sleep disorder",
    "SYS_AVG": "Systolic BP",
    "DIA_AVG":  "Diastolic BP",
    "RIAGENDR": "Gender",
}

def load_artifact(path: str = "models/artifact.pkl") -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)

def get_risk_at_5yr(model, X: pd.DataFrame, time_max: float) -> float:
    time_points = np.linspace(0, time_max, 100)
    surv_fn = model.predict_survival_function(X)[0]
    surv_probs = surv_fn(time_points)
    idx = np.argmin(np.abs(time_points - 60))  # 60 months = 5 years
    return float(1 - surv_probs[idx])

def predict(artifact: dict, request_data: dict) -> dict:
    rsf_full    = artifact["rsf_full"]
    rsf_age     = artifact["rsf_age"]
    means       = artifact["feature_means"]
    time_max    = artifact["time_max"]

    X_full = pd.DataFrame([{
        "SLD010H":  request_data["sleep_hours"],
        "SLQ060":   request_data["sleep_disorder"],
        "SYS_AVG":  request_data["systolic_bp"],
        "DIA_AVG":  request_data["diastolic_bp"],
        "RIDAGEYR": request_data["age"],
        "RIAGENDR": request_data["gender"],
    }])
    X_age = X_full[["RIDAGEYR"]]

    risk_full = get_risk_at_5yr(rsf_full, X_full, time_max)
    risk_age  = get_risk_at_5yr(rsf_age, X_age, time_max)

    # Explanation: how much does each feature shift risk vs. using the mean?
    effects = []
    for col in X_full.columns:
        if col == "RIDAGEYR":
            continue
        temp = X_full.copy()
        temp[col] = means[col]
        risk_without = get_risk_at_5yr(rsf_full, temp, time_max)
        delta = risk_full - risk_without
        effects.append({
        "feature": col,
        "display_name": NAME_MAP.get(col, col),
        "direction": "higher" if delta > 0 else "lower",
        "effect_pct": round(abs(delta) * 100, 2),
        "message": f"{NAME_MAP.get(col, col)} makes your risk {round(abs(delta) * 100, 2)}% {'higher' if delta > 0 else 'lower'}"
    })

    effects.sort(key=lambda x: x["effect_pct"], reverse=True)

    return {
        "risk_5yr_full":          round(risk_full, 4),
        "risk_5yr_age_baseline":  round(risk_age, 4),
        "risk_difference":        round(risk_full - risk_age, 4),
        "explanation":            effects,
    }