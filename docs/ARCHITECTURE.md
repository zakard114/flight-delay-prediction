# Architecture

The summary infographic and request path also appear on the [repository README](../README.md#architecture).

![Live path — Browser → FastAPI → saved pipeline](images/architecture/live-path.png)

**Live path:** User → Fly FastAPI → `static/index.html` scoring page → `GET /health` and `POST /predict` → `models/delay_pipeline.joblib`. The cloud process does not train.

**Request path:** enter the scheduled flight → **Score this flight** → `POST /predict` → `delay_probability` and `delayed` → the page draws the probability and the bar. The amber **High delay risk** line appears only when the probability is at least 0.5.

Offline: `data/flights.csv` → `src/train.py` → `models/delay_pipeline.joblib`. The CSV is not copied into the image.

```mermaid
flowchart TD
  User["User"] --> Page["Browser static/index.html"]
  Page --> Health["GET /health"]
  Page --> Predict["POST /predict"]
  Health --> API["FastAPI src/predict.py"]
  Predict --> API
  API --> Model[("models/delay_pipeline.joblib")]
  Train["Offline src/train.py"] -.-> Model
  Fly["Fly flight-delay-prediction"] --> API
```

## ASCII

```text
Browser → FastAPI → delay_pipeline.joblib
GET /  scoring page
GET /health
POST /predict
Offline: train.py → joblib
```
