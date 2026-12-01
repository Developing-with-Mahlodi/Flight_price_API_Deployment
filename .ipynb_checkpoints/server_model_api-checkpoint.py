"""
serve_api_class.py - FastAPI server for the trained flight price model with
persistent prediction logging and an endpoint to attach actual prices later,
so a retraining pipeline can pick them up.

PREREQUISITE:
'flight_price_model.pkl' in this folder (a fitted sklearn Pipeline that
takes the raw columns: airline, from, to, class, stop, day_of_week,
dep_time_block, arr_time_block, duration_mins, days_left).

ENV VARS:
  DATABASE_URL - where predictions are logged (see note below)
  API_KEY      - required to call /actual-price/* and /feedback/export
  PORT         - set automatically by Render

RUN: python serve_api_class.py
THEN: Open http://127.0.0.1:8000/docs
"""


import os
import sys
import uuid
import joblib
import uvicorn
import requests
import pandas as pd
from typing import Optional
from pydantic import BaseModel
from datetime import datetime, timezone
from sqlalchemy import Column, DatTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from fastapi import Depends, FastAPI, Header, HTTPException

