import os
import sys
import joblib
import uvicorn
import requests
import pandas as pd
from typing import Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException


MODEL_PATH = 'Flight_price_model2.pkl'
FEEDBACK_FILE = 'incoming_feedback_data.csv'

if not os.path.exists(MODEL_PATH):
    sys.exit(
        f'{MODEL_PATH} not founf in this folder.\n'
        'Run flight_price_prediction.py (or the notebook) first to train.'
        'and save the model, then re-run this script.'
        )

# Load the model once at startup, not on every request - much faster than reloading.
# the pipeline from the disk on every single prediction.

model = joblib.load(MODEL_PATH)
app   = FastAPI(title = 'Flight Price Prediction API')

def get_inr_to_ngn_rate() -> float:
    ''' Fetch a live INR -> NGN rate; fallback to a fixed rate if the request fails. '''
    try:
        response = requests.get('https://open.er-api.com/v6/latest/INR', timeout=3)
        response.raise_for_status
        return float(response.json()['rates']['NGN'])
    
    except Exception as exc:
        print(f'Could not fetch live rate ({exc}); using fallback rate')
        return 18.50 # Fallback conversion rate


class FlightInput(BaseModel):
    airline        : str
    from_city      : str
    to_city        : str
    travel_class   : str
    stop           : str
    days_of_week   : str
    dep_time_block : str
    arr_time_block : str
    duration_mins  : float
    days_left      : int
    actual_price   : Optional[float] = None

@app.get('/')
def health_check():
    return {'status' : 'ok', 'message' : 'Flight Price Prediction API is running.'}

@app.post('/predict')
def predict (data : FlightInput):
    input_dict = {
        'airline'        : [data.airline],
        'from'           : [data.from_city],
        'to'             : [data.to_city],
        'class'          : [data.travel_class],
        'stop'           : [data.stop],
        'days_of_week'    : [data.days_of_week],
        'dep_time_block' : [data.dep_time_block],
        'arr_time_block' : [data.arr_time_block],
        'duration_mins'  : [data.duration_mins],
        'days_left'      : [data.days_left],
    }

    df_input = pd.DataFrame(input_dict)

    try:
        predicted_inr = float(model.predict(df_input)[0])
    except Exception as exc:
        #e.g, an airline/city/day value the model has never seen
        raise HTTPException(status_code = 400, detail = f'Could not score this input: {(exc)}')

    ngn_rate      = get_inr_to_ngn_rate()
    predicted_ngn = round(predicted_inr * ngn_rate, 2)

    #Log the requests for a possible future retraining process

    log_dict = input_dict.copy()
    log_dict['predicted_price_inr'] = [predicted_inr]
    log_dict['exchange_rate']       = [ngn_rate]
    log_dict['predicted_price_ngn'] = [predicted_ngn]
    log_dict['actual_price']        = [data.actual_price]

    pd.DataFrame(log_dict).to_csv(FEEDBACK_FILE, mode = 'a', header = not os.path.exists(FEEDBACK_FILE), index = False)

    return{
        'predicted_price_inr' : f'{predicted_inr:,.2f} Indian Rupees',
        'exchange_rate_used'  : f'1 INR = {ngn_rate:.2f} NGN',
        'predicted_price_ngn' : f'{predicted_ngn:,.2f} naira',
        'status'              : 'Logged Successfully!',
    }
    
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    print(f'Loaded model from {MODEL_PATH}.')
    uvicorn.run(app, host = '0.0.0.0', port = port)
    
