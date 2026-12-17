# Flight arrival delay risk

Score whether a US domestic flight will arrive more than 15 minutes late. The score is computed from information that is known before departure. The product is the risk score itself.

## Problem

Airline operations need a signal before the aircraft leaves. The question is whether this flight will arrive more than 15 minutes late. The model is a binary classifier trained on the public 2015 on-time performance table. Training is a script. Scoring is a small HTTP service. The same service runs in Docker.

Out of scope: car price, telco churn, credit risk, and clothing. This is not an add-on for a booking site.

## Target and sample

- Source file: [2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays), `flights.csv`. The full file is not in this repository. See `data/README.md`.
- Rows used: the first 200,000 rows of that file. In this file those rows are 1–13 January 2015. This is not a random sample and not a full-year sample.
- Label: `delayed = 1` when `ARRIVAL_DELAY > 15`. Otherwise `0`.
- Rows with a missing `ARRIVAL_DELAY` are left out of training. In this slice that is 5,599 rows (cancelled flights plus diverted flights).
- Split: 60% train, 20% validation, 20% test, `random_state=1`. Train 116,640 rows, validation 38,880, test 38,881.

## Inputs

Used:

- `AIRLINE`
- `ORIGIN_AIRPORT`
- `DESTINATION_AIRPORT`
- hour of `SCHEDULED_DEPARTURE`
- hour of `SCHEDULED_ARRIVAL`
- `DISTANCE`
- `DAY_OF_WEEK`

`SCHEDULED_TIME` moves with `DISTANCE` (correlation about 0.98), so the draft keeps distance only. `DAY_OF_WEEK` 3 appears on only one date inside these 13 days.

Not used as inputs: the five delay-cause minute columns, `CANCELLATION_REASON`, `CANCELLED`, `DIVERTED`, actual departure and arrival times, and actual airborne time. Those are known only after the outcome, or they are the outcome. `ARRIVAL_DELAY` is used only to build the label.

## Model

Compared on the validation ROC-AUC, same split and same inputs:

| Model | Setting | Validation ROC-AUC |
|---|---|---:|
| Logistic regression | `C` 0.1, 1, and 10 | 0.684 |
| Random forest | depth 12, 80 trees | 0.690 |
| Random forest | depth 20, 80 trees | 0.701 |
| XGBoost | depth 3, 120 trees | 0.698 |
| XGBoost | depth 6, 120 trees | 0.715 |

Selected model: XGBoost `max_depth=6`, `n_estimators=120`, `learning_rate=0.1`. Validation ROC-AUC 0.715. Test ROC-AUC, measured once after selection, 0.726.

`src/train.py` fits that pipeline again and writes `models/delay_pipeline.joblib`. The checked-in artifact matches those two scores.

## Run the API

Python 3.11. From the repository root, create a virtual environment and install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train.py
python src/predict.py
```

On bash the activate command is `source .venv/bin/activate`. `.venv/` stays out of git.

`train.py` reads `data/flights.csv`, which you download yourself. If that file is absent, skip training and use the saved pipeline.

Service: http://127.0.0.1:9696

`GET /` is the scoring page. `GET /health` and `POST /predict` stay the API.

```http
GET /health
POST /predict
```

```json
{"AIRLINE":"DL","ORIGIN_AIRPORT":"ATL","DESTINATION_AIRPORT":"SLC","DAY_OF_WEEK":4,"SCHEDULED_DEPARTURE":800,"SCHEDULED_ARRIVAL":1030,"DISTANCE":1590}
```

`SCHEDULED_DEPARTURE` and `SCHEDULED_ARRIVAL` are HHMM integers. The response for this body is:

```json
{"delay_probability":0.062,"delayed":0}
```

`delayed` is 1 when the probability is at least 0.5. The probability is the score.

## Docker

```powershell
docker build -t flight-delay .
docker run --rm -p 9696:9696 flight-delay
```

The image copies `src/` and `models/delay_pipeline.joblib`. It does not copy the CSV. A local run of this image returned the same `/health` and the same example prediction as above.

## Live service

https://flight-delay-prediction.fly.dev

`GET /` is the scoring page. `GET /health` returns `{"status":"ok"}`. The example `POST /predict` above returns `{"delay_probability":0.062,"delayed":0}`. The page shows that probability, and the amber line only when the probability is at least 0.5. The machine runs in Singapore. It stops when idle and starts again on the next request.

## Limits

The metrics describe the first 200,000 rows of the 2015 file, which cover 1–13 January only. They are not a full-year result. Airport codes with few rows in that slice are unstable. The 0.5 cutoff was not tuned.
