"""저장된 파이프라인으로 0.5 기준 점수와 입력 열 중요도를 적는다.

models/delay_pipeline.joblib 은 읽기만 한다.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score

from train import FEATURES, MODEL_PATH, ROOT, load_rate_frame, split_frame

OUT_PATH = ROOT / "models" / "score_report.json"
CUTOFF = 0.5


def counts_at_cutoff(y_true, proba) -> dict:
    pred = (proba >= CUTOFF).astype(int)
    matrix = confusion_matrix(y_true, pred, labels=[0, 1])
    # confusion_matrix: 0.5 기준으로 맞춘 칸과 틀린 칸. 목적: 확률 순서가 아니라 라벨 하나를 고른 결과를 보기 위함.
    # 이 시점: 모델은 이미 저장돼 있고, 기준점은 바꾸지 않는다.
    return {
        "cutoff": CUTOFF,
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        # precision_score: 지연이라고 한 것 중 실제 지연 비율. 목적: 0.5 라벨의 정확도를 보기 위함.
        # 이 시점: 같은 예측 라벨을 재현율과 같이 센다.
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        # recall_score: 실제 지연 중 지연이라고 맞춘 비율. 목적: 0.5에서 놓친 지연이 얼마나 되는지 보기 위함.
        # 이 시점: 기준점은 0.5 그대로다.
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }


def column_auc_drop(pipeline, frame) -> list[dict]:
    y_true = frame["delayed"]
    base = float(roc_auc_score(y_true, pipeline.predict_proba(frame[FEATURES])[:, 1]))
    order = np.random.default_rng(1).permutation(len(frame))
    drops = []
    for column in FEATURES:
        shuffled = frame.copy()
        shuffled[column] = frame[column].to_numpy()[order]
        auc = float(roc_auc_score(y_true, pipeline.predict_proba(shuffled[FEATURES])[:, 1]))
        drops.append({"column": column, "val_auc_drop": round(base - auc, 4)})
    drops.sort(key=lambda item: item["val_auc_drop"], reverse=True)
    return drops


def main() -> None:
    pipeline = joblib.load(MODEL_PATH)
    # joblib.load: 저장된 학습 파이프라인을 읽는다. 목적: 다시 맞추지 않고 지금 서비스 모델을 재기 위함.
    # 이 시점: 파일은 models/delay_pipeline.joblib 이다.
    rate = load_rate_frame()
    _train_df, val_df, test_df = split_frame(rate)
    val_proba = pipeline.predict_proba(val_df[FEATURES])[:, 1]
    test_proba = pipeline.predict_proba(test_df[FEATURES])[:, 1]
    report = {
        "artifact": "models/delay_pipeline.joblib",
        "train_metrics": "models/train_metrics.json",
        "val_roc_auc": round(float(roc_auc_score(val_df["delayed"], val_proba)), 4),
        "test_roc_auc": round(float(roc_auc_score(test_df["delayed"], test_proba)), 4),
        "validation_at_0_5": counts_at_cutoff(val_df["delayed"], val_proba),
        "test_at_0_5": counts_at_cutoff(test_df["delayed"], test_proba),
        "validation_column_auc_drop": column_auc_drop(pipeline, val_df),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
