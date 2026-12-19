# Flight delay risk

![Flight delay risk — night flight cover](docs/images/flight-delay-risk-cover.png)

**One flight in. A delay probability out.** Binary score for whether a US domestic flight arrives more than 15 minutes late, using only what is known before departure.

**Capstone 1 (Machine Learning Zoomcamp 2026).** The product is the score itself.

**Live page:** https://flight-delay-prediction-yrx2.onrender.com/

## For reviewers (start here)

1. **Live page:** https://flight-delay-prediction-yrx2.onrender.com/ — open it, leave the sample flight, choose **Score this flight**. The documented low example returns `0.062`. Fly remains at https://flight-delay-prediction.fly.dev/.
2. **Health:** https://flight-delay-prediction-yrx2.onrender.com/health
3. **How the model was chosen:** [Model](#model) and [`src/compare_models.py`](src/compare_models.py)
4. **Run without retraining:** [Quick start](#quick-start) — the saved pipeline is already in the repo. The CSV is not.

A push to `main` rebuilds the Render service. Fly still serves the last `flyctl deploy`. See [Deploy](#deploy).

## Mission

**Show the delay risk before departure.**

The page takes one scheduled flight and returns one probability. There is no admin console on this service. Training stays on your machine. The cloud image only loads `models/delay_pipeline.joblib`.

## Table of contents

- [For reviewers (start here)](#for-reviewers-start-here)
- [Mission](#mission)
- [Problem](#problem)
- [Data](#data)
- [Status](#status)
- [Quick demo](#quick-demo)
- [Model](#model)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Scoring page](#scoring-page)
- [Deploy](#deploy)
- [Limits](#limits)
- [Evaluation](#evaluation)
- [License](#license)

---

## Problem

Airline operations need a signal before the aircraft leaves: will this flight arrive more than 15 minutes late?

This repository trains a binary classifier on the public 2015 on-time table, exports that training to a script, and serves the saved pipeline from one FastAPI process. Docker runs the same process. The live page is that process.

Out of scope for this capstone: car price, telco churn, credit risk, and clothing. This is not an add-on on a booking site.

[↑ Contents](#table-of-contents)

---

## Data

Per the [course project rules](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/projects/README.md), the CSV is not in git. Download instructions: [`data/README.md`](data/README.md).

| Item | Detail |
|------|--------|
| Source | [2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays), `flights.csv` |
| Rows used | The first 200,000 rows. In this file that is 1–13 January 2015. Not a random sample and not a full year |
| Label | `delayed = 1` when `ARRIVAL_DELAY > 15`, else `0` |
| Left out | 5,599 rows with a missing `ARRIVAL_DELAY` (cancelled plus diverted) |
| Split | 60% train, 20% validation, 20% test, `random_state=1`. Train 116,640, validation 38,880, test 38,881 |

Inputs known before departure: `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, hour of `SCHEDULED_DEPARTURE`, hour of `SCHEDULED_ARRIVAL`, `DISTANCE`, `DAY_OF_WEEK`.

`SCHEDULED_TIME` moves with `DISTANCE` (correlation about 0.98), so the model keeps distance only. Not used as inputs: delay-cause minutes, `CANCELLATION_REASON`, `CANCELLED`, `DIVERTED`, and actual departure, airborne, and arrival times. `ARRIVAL_DELAY` builds the label only.

[↑ Contents](#table-of-contents)

---

## Status

**Scoring service is public.** The page, `/health`, and `/predict` answer on Render at https://flight-delay-prediction-yrx2.onrender.com/. Fly remains at https://flight-delay-prediction.fly.dev/. Both can cold-start, so the first call can be slow.

**What a push does:** a push to `main` rebuilds the Render service. Fly still serves the last `flyctl deploy`.

[↑ Contents](#table-of-contents)

---

## Quick demo

Open https://flight-delay-prediction-yrx2.onrender.com/ and score the prefilled flight.

```json
{"AIRLINE":"DL","ORIGIN_AIRPORT":"ATL","DESTINATION_AIRPORT":"SLC","DAY_OF_WEEK":4,"SCHEDULED_DEPARTURE":800,"SCHEDULED_ARRIVAL":1030,"DISTANCE":1590}
```

Response:

```json
{"delay_probability":0.062,"delayed":0}
```

`SCHEDULED_DEPARTURE` and `SCHEDULED_ARRIVAL` are HHMM integers. `delayed` is 1 when the probability is at least 0.5. The page draws the amber line only in that case. This example stays on the sky-blue score.

[↑ Contents](#table-of-contents)

---

## Model

Same split, same inputs, validation ROC-AUC. Re-run: `python src/compare_models.py`. That script does not replace the saved pipeline.

| Model | Setting | Validation ROC-AUC |
|---|---|---:|
| Logistic regression | `C=0.1` | 0.6835 |
| Logistic regression | `C=1` | 0.6839 |
| Logistic regression | `C=10` | 0.6840 |
| Random forest | depth 12, 80 trees | 0.6896 |
| Random forest | depth 20, 80 trees | 0.7008 |
| XGBoost | depth 3, 120 trees | 0.6977 |
| XGBoost | depth 6, 120 trees | 0.7154 |

Selected model: XGBoost `max_depth=6`, `n_estimators=120`, `learning_rate=0.1`. Test ROC-AUC, measured once after selection, **0.7263**.

`src/train.py` fits that pipeline and writes `models/delay_pipeline.joblib`. `src/score_report.py` only reads it. At cutoff 0.5, test precision is **0.6425** and test recall is **0.2150**. Shuffling one validation column at a time drops ROC-AUC most for `AIRLINE`, then `DAY_OF_WEEK`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, arrival hour, departure hour, and `DISTANCE`. Numbers: [`models/score_report.json`](models/score_report.json).

Logistic `C` runs warn that `lbfgs` stops at 400 iterations because `DISTANCE` is not scaled. The ranking above is unchanged.

[↑ Contents](#table-of-contents)

---

## Quick start

Python 3.11. From the clone root. The CSV is required only if you retrain.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/predict.py
```

On bash: `source .venv/bin/activate`. `.venv/` stays out of git.

Open http://127.0.0.1:9696/ . `GET /health` and `POST /predict` are the API. `GET /` is the scoring page.

Retrain and compare, after `data/flights.csv` is in place:

```powershell
python src/train.py
python src/compare_models.py
python src/score_report.py
```

[↑ Contents](#table-of-contents)

---

## Architecture

![Live scoring path — browser, FastAPI, saved pipeline](docs/images/architecture/live-path.png)

**Live path (diagram):** User → Render or Fly FastAPI → scoring page → `GET /health` and `POST /predict` → read `models/delay_pipeline.joblib` baked into the image. Training does not run in the cloud.

**Request path (short):** enter the scheduled flight → **Score this flight** → `POST /predict` → `delay_probability` and `delayed` → the page draws the probability and the bar. The amber **High delay risk** line appears only when the probability is at least 0.5.

Technical graph (compact — left-to-right):

```mermaid
%%{init: {'theme':'base', 'themeVariables': {'primaryColor':'#13293D','primaryTextColor':'#F4F7FA','primaryBorderColor':'#4BA3C7','lineColor':'#4BA3C7','secondaryColor':'#0B1F33','tertiaryColor':'#0B1F33','background':'#0B1F33','mainBkg':'#13293D','nodeBorder':'#4BA3C7','clusterBkg':'#0B1F33','titleColor':'#F4F7FA','edgeLabelBackground':'#0B1F33','fontFamily':'Inter, sans-serif'}}}%%
flowchart LR
  U["User"] --> B["Browser scoring page"]
  B --> P["FastAPI :9696"]
  P --> H["GET /health"]
  P --> A["POST /predict"]
  A --> M[("delay_pipeline.joblib")]
  T["train.py offline"] -.-> M
  F["Fly"] --> P
```

Step-by-step Mermaid (TD) and ASCII: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

[↑ Contents](#table-of-contents)

---

## Project structure

```text
src/train.py            # fit the selected XGBoost pipeline
src/compare_models.py   # logistic, random forest, XGBoost on one split
src/score_report.py     # precision, recall, column shuffle on the saved pipeline
src/predict.py          # GET /, GET /health, POST /predict
static/index.html       # scoring page
docs/                   # architecture, numbered scoring-page capture
models/                 # joblib, metrics JSON
notebooks/eda_day1.ipynb
data/README.md          # how to get flights.csv
Dockerfile
fly.toml
render.yaml
```

[↑ Contents](#table-of-contents)

---

## Scoring page

### Scoring page (numbered callouts)

Scoring panel, 19 December 2026. Sample flight DL ATL → SLC, day 4, departure 0800, arrival 1030, 1590 miles. `POST /predict` returned `{"delay_probability":0.062,"delayed":0}`, and the panel drew **6.2%**. The live Render page returns the same `0.062` for that sample.

![Scoring page — numbered callouts](docs/images/scoring-page-callouts.png)

> Capture of the scoring panel after **Score this flight**. The amber **High delay risk** line is not in this frame, because 6.2% is under 0.5.

| # | UI element | What it does |
|---|------------|--------------|
| 1 | Title and pre-departure note | Names the product and says the score uses only what is known before departure |
| 2 | Service status | `GET /health`. This capture shows **Scoring service operational.** |
| 3 | Flight details | Airline, origin, destination, day of week, scheduled departure, scheduled arrival, distance |
| 4 | Score this flight | Sends those fields to `POST /predict` |
| 5 | Delay probability | The API probability, shown here as **6.2%** |
| 6 | Probability bar | The same probability drawn as a bar. Sky blue while the score stays under 0.5 |

Markers **1–6** match [`docs/images/marker_coords.json`](docs/images/marker_coords.json). Plain capture: [`docs/images/scoring-page-plain.png`](docs/images/scoring-page-plain.png).

[↑ Contents](#table-of-contents)

---

## Deploy

**Fly (what is live):** app `flight-delay-prediction`, region `sin`, port 9696, 1 GB shared CPU. The image is built on the author machine with `flyctl deploy --local-only`. The machine uses `min_machines_running = 0`, so it stops when idle.

```powershell
docker build -t flight-delay .
docker run --rm -p 9696:9696 flight-delay
```

The image copies `src/`, `static/`, and `models/delay_pipeline.joblib`. It does not copy the CSV. A local container returned the same `/health` body and the same `0.062` example.

**Render (what is live):** https://flight-delay-prediction-yrx2.onrender.com/ — Docker web service from [`render.yaml`](render.yaml), oregon, free plan, health check `/health`. The service name is `flight-delay-prediction-yrx2` because `flight-delay-prediction` was already taken. On 19 December 2026, `/health` returned `{"status":"ok"}` and the sample flight returned `{"delay_probability":0.062,"delayed":0}`. The free plan can cold-start.

[↑ Contents](#table-of-contents)

---

## Limits

The metrics describe 1–13 January 2015 only. They are not a full-year result. Rare airport codes in that slice are unstable. The 0.5 cutoff was not tuned. At that cutoff the model flags few flights, so recall stays near 0.22.

[↑ Contents](#table-of-contents)

---

## Evaluation

Course criteria: [projects README](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/projects/README.md). Scores use that rubric only. A reviewer scores the evidence directly.

| # | Criterion | Max | Score | Evidence |
|---|---|---:|---:|---|
| 1 | Problem description | 2 | 2 | [Problem](#problem): who needs the score, `ARRIVAL_DELAY > 15`, and what is out of scope |
| 2 | EDA | 2 | 2 | [`notebooks/eda_day1.ipynb`](notebooks/eda_day1.ipynb): missing values, target, leakage, seeded split; column shuffle in [`models/score_report.json`](models/score_report.json) |
| 3 | Model training | 3 | 3 | [Model](#model), [`src/compare_models.py`](src/compare_models.py): logistic, random forest, XGBoost; winner XGBoost, validation 0.7154, test 0.7263 |
| 4 | Export notebook to script | 1 | 1 | [`src/train.py`](src/train.py) → [`models/delay_pipeline.joblib`](models/delay_pipeline.joblib) |
| 5 | Reproducibility | 1 | 1 | [Quick start](#quick-start), [`data/README.md`](data/README.md), `random_state=1` |
| 6 | Model deployment | 1 | 1 | [`src/predict.py`](src/predict.py), live `GET /` and `POST /predict` |
| 7 | Dependency and environment | 2 | 2 | [`requirements.txt`](requirements.txt) pins and the venv steps in [Quick start](#quick-start) |
| 8 | Containerization | 2 | 2 | [`Dockerfile`](Dockerfile), [Deploy](#deploy): `docker build` / `docker run`; `/health` ok, sample `0.062` |
| 9 | Cloud deployment | 2 | 2 | Live https://flight-delay-prediction-yrx2.onrender.com/ — `POST /predict` → `0.062`, `delayed=0` |
| — | Total | 16 | 16 | |
| 10 | Peer review | 3 | 0 | After the course form opens |

[↑ Contents](#table-of-contents)

---

## License

The 2015 on-time table belongs to its publishers (US DOT / the Kaggle dataset). Their terms apply. A code license is not set in this repository yet.

[↑ Contents](#table-of-contents)
