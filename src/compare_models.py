"""같은 분할로 로지스틱, 랜덤 포레스트, XGBoost를 맞추고 검증 ROC-AUC를 적는다.

고른 모델 파일 models/delay_pipeline.joblib 은 여기서 바꾸지 않는다.
"""

from __future__ import annotations

import json

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from train import CAT_COLS, FEATURES, NUM_COLS, ROOT, build_pipeline, load_rate_frame, split_frame

OUT_PATH = ROOT / "models" / "compare_metrics.json"


def prep():
    ready = build_pipeline().named_steps["prep"]
    return ready


def val_auc(model, train_df, val_df) -> float:
    pipe = Pipeline([("prep", prep()), ("model", model)])
    pipe.fit(train_df[FEATURES], train_df["delayed"])
    # fit: 학습 행으로 이 후보만 맞춘다. 목적: 검증 ROC-AUC를 서로 비교하기 위함.
    # 이 시점: 분할은 끝났고, 서비스에 저장된 파이프라인은 아직 건드리지 않는다.
    scores = pipe.predict_proba(val_df[FEATURES])[:, 1]
    # predict_proba: 검증 행의 지연 확률. 목적: 0/1 라벨이 아니라 순서로 ROC-AUC를 내기 위함.
    # 이 시점: 이 후보의 학습이 막 끝났다.
    return round(float(roc_auc_score(val_df["delayed"], scores)), 4)
    # roc_auc_score: 확률 순서가 실제 지연과 얼마나 맞는지. 목적: 후보를 고르는 지표.
    # 이 시점: 테스트 행은 쓰지 않는다.


def main() -> None:
    rate = load_rate_frame()
    train_df, val_df, _test_df = split_frame(rate)
    rows = []

    for c_value in (0.1, 1.0, 10.0):
        auc = val_auc(
            LogisticRegression(C=c_value, max_iter=400, random_state=1),
            train_df,
            val_df,
        )
        # LogisticRegression: 직선 경계의 이진 분류. 목적: 나무 모델과 같은 분할에서 비교하기 위함.
        # 이 시점: C만 바꾸고 입력 스케일은 train.py와 같이 거리 원값이다.
        row = {"model": "logistic", "C": c_value, "val_roc_auc": auc}
        rows.append(row)
        print(json.dumps(row), flush=True)

    for depth in (12, 20):
        auc = val_auc(
            RandomForestClassifier(
                n_estimators=80,
                max_depth=depth,
                random_state=1,
                n_jobs=-1,
            ),
            train_df,
            val_df,
        )
        # RandomForestClassifier: 나무를 여러 개 모아 평균하는 분류기. 목적: 깊이만 바꿔 튜닝하기 위함.
        # 이 시점: 나무 80그루, 학습 행만 사용한다.
        row = {"model": "random_forest", "max_depth": depth, "n_estimators": 80, "val_roc_auc": auc}
        rows.append(row)
        print(json.dumps(row), flush=True)

    for depth in (3, 6):
        auc = val_auc(
            XGBClassifier(
                n_estimators=120,
                max_depth=depth,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="auc",
                random_state=1,
                n_jobs=-1,
                tree_method="hist",
            ),
            train_df,
            val_df,
        )
        row = {"model": "xgboost", "max_depth": depth, "n_estimators": 120, "learning_rate": 0.1, "val_roc_auc": auc}
        rows.append(row)
        print(json.dumps(row), flush=True)

    payload = {
        "rows_read": 200_000,
        "random_state": 1,
        "features": FEATURES,
        "categorical": CAT_COLS,
        "numeric": NUM_COLS,
        "candidates": rows,
        "selected": "xgboost max_depth=6 n_estimators=120 learning_rate=0.1",
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(str(OUT_PATH), flush=True)


if __name__ == "__main__":
    main()
