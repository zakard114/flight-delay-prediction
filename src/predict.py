"""저장해 둔 모델로 출발 전 지연 확률을 돌려준다.

GET /
GET /health
POST /predict
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "delay_pipeline.joblib"))
PORT = int(os.environ.get("PORT", "9696"))

app = FastAPI(title="flight delay risk")
pipeline = joblib.load(MODEL_PATH)
STATIC_DIR = ROOT / "static"
PAGE = STATIC_DIR / "index.html"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class FlightRequest(BaseModel):
    AIRLINE: str
    ORIGIN_AIRPORT: str
    DESTINATION_AIRPORT: str
    DAY_OF_WEEK: int = Field(ge=1, le=7)
    SCHEDULED_DEPARTURE: int = Field(ge=0, le=2400)
    SCHEDULED_ARRIVAL: int = Field(ge=0, le=2400)
    DISTANCE: float = Field(gt=0)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(PAGE)
    # 루트는 점수 화면이다. 헤더·폼·확률 바가 이 파일에 있다.


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(flight: FlightRequest) -> dict[str, float | int]:
    frame = pd.DataFrame(
        [
            {
                "AIRLINE": flight.AIRLINE,
                "ORIGIN_AIRPORT": flight.ORIGIN_AIRPORT,
                "DESTINATION_AIRPORT": flight.DESTINATION_AIRPORT,
                "DAY_OF_WEEK": flight.DAY_OF_WEEK,
                "dep_hour": flight.SCHEDULED_DEPARTURE // 100,
                "arr_hour": flight.SCHEDULED_ARRIVAL // 100,
                "DISTANCE": flight.DISTANCE,
            }
        ]
    )
    probability = float(pipeline.predict_proba(frame)[:, 1][0])
    return {
        "delay_probability": round(probability, 4),
        "delayed": int(probability >= 0.5),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
