
FROM python:3.15.2 -slim

WORKDIR /app

COPY requirements.txt .
RUN  pip install --no-cache-dir -r requirements.txt

COPY server_api.py Flight_price_model2.pkl ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn server_api:app --host 0.0.0.0 --port ${PORT: -8000}"]