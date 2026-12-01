"""
serve_api.py — practical, lightweight API server for the trained flight
price model.

Unlike flight_price_prediction.py (the full teaching script, which loads
business.csv/economy.csv and retrains everything from scratch every time
it runs), this script does ONE thing: load the already-saved
`flight_price_model.pkl` and serve predictions over HTTP.

Prerequisite: run flight_price_prediction.py (or the notebook) at least
once so that `flight_price_model.pkl` exists in this folder.

Run it with:
    python serve_api.py

Then, from another terminal (or Postman, or your own app):
    curl -X POST http://127.0.0.1:8000/predict \\
      -H "Content-Type: application/json" \\
      -d '{
            "airline": "Indigo",
            "from_city": "Delhi",
            "to_city": "Mumbai",
            "travel_class": "Economy",
            "stop": "non-stop",
            "day_of_week": "Monday",
            "dep_time_block": "Morning",
            "arr_time_block": "Evening",
            "duration_mins": 130,
            "days_left": 10
          }'

Interactive docs (try it from a browser, no code needed):
    http://127.0.0.1:8000/docs
"""
import os
import sys
from typing import Optional

import joblib
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = "flight_price_model.pkl"
FEEDBACK_FILE = "incoming_feedback_data.csv"

if not os.path.exists(MODEL_PATH):
    sys.exit(
        f"'{MODEL_PATH}' not found in this folder.\n"
        "Run flight_price_prediction.py (or the notebook) first to train "
        "and save the model, then re-run this script."
    )

# Load once at startup, not on every request — much faster than reloading
# the pipeline from disk on every single prediction.
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Flight Price Prediction API")


def get_inr_to_ngn_rate() -> float:
    """Fetch a live INR->NGN rate; fall back to a fixed rate if the request fails."""
    try:
        response = requests.get("https://open.er-api.com/v6/latest/INR", timeout=3)
        response.raise_for_status()
        return float(response.json()["rates"]["NGN"])
    except Exception as exc:
        print(f"Could not fetch live rate ({exc}); using fallback rate.")
        return 18.50  # fallback conversion rate


class FlightInput(BaseModel):
    airline: str
    from_city: str
    to_city: str
    travel_class: str
    stop: str
    day_of_week: str
    dep_time_block: str
    arr_time_block: str
    duration_mins: float
    days_left: int
    # Optional[float], NOT float — a plain `float = None` field looks
    # optional but FastAPI/Pydantic will reject a missing or null value
    # for it with a 422 error. This is the fix for that bug.
    actual_price: Optional[float] = None


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Flight Price Prediction API is running."}


@app.post("/predict")
def predict(data: FlightInput):
    input_dict = {
        "airline": [data.airline],
        "from": [data.from_city],
        "to": [data.to_city],
        "class": [data.travel_class],
        "stop": [data.stop],
        "day_of_week": [data.day_of_week],
        "dep_time_block": [data.dep_time_block],
        "arr_time_block": [data.arr_time_block],
        "duration_mins": [data.duration_mins],
        "days_left": [data.days_left],
    }
    df_input = pd.DataFrame(input_dict)

    try:
        predicted_inr = float(model.predict(df_input)[0])
    except Exception as exc:
        # e.g. an airline/city/day value the model has never seen
        raise HTTPException(status_code=400, detail=f"Could not score this input: {exc}")

    ngn_rate = get_inr_to_ngn_rate()
    predicted_ngn = round(predicted_inr * ngn_rate, 2)

    # Log the request for a possible future retraining pass.
    log_dict = input_dict.copy()
    
    log_dict["predicted_price_inr"] = [predicted_inr]
    log_dict["exchange_rate"] = [ngn_rate]
    log_dict["predicted_price_ngn"] = [predicted_ngn]
    log_dict["actual_price"] = [data.actual_price]
    
    pd.DataFrame(log_dict).to_csv(
        FEEDBACK_FILE, mode="a",
        header=not os.path.exists(FEEDBACK_FILE), index=False,
    )
    
    return {
        "predicted_price_inr": f"{predicted_inr:,.2f} Indian Rupies",
        "exchange_rate_used": f"1 INR = {ngn_rate:.2f} NGN",
        "predicted_price_ngn": f"{predicted_ngn:,.2f} Naira",
        "status": "Logged successfully",
    }
    
if __name__ == "__main__":
    print(f"Loaded model from '{MODEL_PATH}'.")
    print("Starting FAstAPI server on http://127.0.0.1:8000 (docs at /docs) ...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
