"""고른 XGBoost 파이프라인을 다시 맞추고 models/에 저장한다.

앞 20만 행, 도착 지연 분이 있는 행만. 학습 60% / 검증 20% / 테스트 20%, random_state=1.
타깃은 ARRIVAL_DELAY > 15. 검증으로 고른 설정은 max_depth=6, n_estimators=120, learning_rate=0.1.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "flights.csv"
MODEL_PATH = ROOT / "models" / "delay_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "train_metrics.json"

READ_ROWS = 200_000
CAT_COLS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "DAY_OF_WEEK"]
NUM_COLS = ["dep_hour", "arr_hour", "DISTANCE"]
FEATURES = CAT_COLS + NUM_COLS


def load_rate_frame() -> pd.DataFrame:
    columns = [
        "AIRLINE",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
        "SCHEDULED_DEPARTURE",
        "SCHEDULED_ARRIVAL",
        "DISTANCE",
        "DAY_OF_WEEK",
        "ARRIVAL_DELAY",
    ]
    frame = pd.read_csv(DATA_PATH, nrows=READ_ROWS, usecols=columns)
    known = frame["ARRIVAL_DELAY"].notna()
    rate = frame.loc[known].copy()
    rate["delayed"] = (rate["ARRIVAL_DELAY"] > 15).astype(int)
    rate["dep_hour"] = rate["SCHEDULED_DEPARTURE"] // 100
    rate["arr_hour"] = rate["SCHEDULED_ARRIVAL"] // 100
    return rate


def split_frame(rate: pd.DataFrame):
    full_train, test_df = train_test_split(rate, test_size=0.2, random_state=1)
    train_df, val_df = train_test_split(full_train, test_size=0.25, random_state=1)
    return train_df, val_df, test_df


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    model = XGBClassifier(
        n_estimators=120,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=1,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline([("prep", preprocess), ("model", model)])


def main() -> None:
    rate = load_rate_frame()
    train_df, val_df, test_df = split_frame(rate)
    pipeline = build_pipeline()
    pipeline.fit(train_df[FEATURES], train_df["delayed"])

    val_auc = float(roc_auc_score(val_df["delayed"], pipeline.predict_proba(val_df[FEATURES])[:, 1]))
    test_auc = float(roc_auc_score(test_df["delayed"], pipeline.predict_proba(test_df[FEATURES])[:, 1]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    metrics = {
        "model": "xgboost",
        "max_depth": 6,
        "n_estimators": 120,
        "learning_rate": 0.1,
        "rows_read": READ_ROWS,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "random_state": 1,
        "val_roc_auc": round(val_auc, 4),
        "test_roc_auc": round(test_auc, 4),
        "artifact": str(MODEL_PATH),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
