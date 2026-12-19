# Serves the Part E API: docker build -t zomato-api . && docker run -p 8000:8000 zomato-api
FROM python:3.12-slim

WORKDIR /app

# XGBoost needs the OpenMP runtime, which the slim image does not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code, data and saved models (the API reads data/ and models/)
COPY . .

ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
