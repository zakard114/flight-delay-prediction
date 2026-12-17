FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY static/ ./static/
COPY models/delay_pipeline.joblib ./models/delay_pipeline.joblib

EXPOSE 9696

CMD ["python", "src/predict.py"]
