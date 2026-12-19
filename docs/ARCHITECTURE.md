# Architecture

The summary infographic and request path also appear on the [repository README](../README.md#architecture).

![Live scoring path — browser, FastAPI, saved pipeline](images/architecture/live-path.png)

**Live path:** User → Render or Fly FastAPI → `static/index.html` scoring page → `GET /health` and `POST /predict` → `models/delay_pipeline.joblib`. The cloud process does not train.

**Request path:** enter the scheduled flight → **Score this flight** → `POST /predict` → `delay_probability` and `delayed` → the page draws the probability and the bar. The amber **High delay risk** line appears only when the probability is at least 0.5.

Offline: `data/flights.csv` → `src/train.py` → `models/delay_pipeline.joblib`. The CSV is not copied into the image.

```mermaid
%%{init: {'theme':'base', 'themeVariables': {'primaryColor':'#13293D','primaryTextColor':'#F4F7FA','primaryBorderColor':'#4BA3C7','lineColor':'#4BA3C7','secondaryColor':'#0B1F33','tertiaryColor':'#0B1F33','background':'#0B1F33','mainBkg':'#13293D','nodeBorder':'#4BA3C7','clusterBkg':'#0B1F33','titleColor':'#F4F7FA','edgeLabelBackground':'#0B1F33','fontFamily':'Inter, sans-serif'}}}%%
flowchart TD
  User["User"] --> Page["Browser scoring page"]
  Page --> Health["GET /health"]
  Page --> Predict["POST /predict"]
  Health --> API["FastAPI src/predict.py"]
  Predict --> API
  API --> Model[("models/delay_pipeline.joblib")]
  Train["Offline src/train.py"] -.-> Model
  Render["Render flight-delay-prediction-yrx2"] --> API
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
