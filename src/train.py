import pickle
import pandas as pd
import numpy as np
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.replace(['.', '-1.0', -1], pd.NA, inplace=True)

    cols = ['PERMTH_EXM', 'MORTSTAT', 'SLD010H', 'SLQ060',
            'BPXSY1', 'BPXSY2', 'BPXDI1', 'BPXDI2',
            'BMXBMI', 'RIDAGEYR', 'RIAGENDR']
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['SYS_AVG'] = df[['BPXSY1', 'BPXSY2']].mean(axis=1)
    df['DIA_AVG']  = df[['BPXDI1', 'BPXDI2']].mean(axis=1)

    critical = ['PERMTH_EXM', 'MORTSTAT', 'SLD010H', 'SLQ060',
                'BPXSY1', 'BMXBMI', 'RIDAGEYR', 'RIAGENDR']
    return df.dropna(subset=critical).copy()


def train_and_save(csv_path: str, model_dir: str = "models/"):
    df = load_and_preprocess(csv_path)
    df['MORTSTAT'] = df['MORTSTAT'].astype(int)

    y = Surv.from_dataframe('MORTSTAT', 'PERMTH_EXM', df)

    rsf_params = dict(n_estimators=200, min_samples_split=10,
                      min_samples_leaf=5, max_depth=8,
                      random_state=42, n_jobs=-1)

    # Full model
    X_full = df[["SLD010H", "SLQ060", "SYS_AVG", "DIA_AVG", "RIDAGEYR", "RIAGENDR"]]
    rsf_full = RandomSurvivalForest(**rsf_params).fit(X_full, y)

    # Age-only baseline
    X_age = df[["RIDAGEYR"]]
    rsf_age = RandomSurvivalForest(**rsf_params).fit(X_age, y)

    # Save everything needed at inference time
    artifact = {
        "rsf_full": rsf_full,
        "rsf_age": rsf_age,
        "feature_means": X_full.mean().to_dict(),  # needed for explanations
        "time_max": df['PERMTH_EXM'].max(),
    }

    import os; os.makedirs(model_dir, exist_ok=True)
    with open(f"{model_dir}/artifact.pkl", "wb") as f:
        pickle.dump(artifact, f)
    print("Models saved.")


if __name__ == "__main__":
    train_and_save("data/nhanes_merged1.csv")