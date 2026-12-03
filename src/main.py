from pathlib import Path
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from supabase import create_client


# Project paths
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from project root
load_dotenv(BASE_DIR.parent / ".env")


# Supabase connection
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase = None

if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


app = FastAPI(
    title="Used Car Price Prediction API",
    description="Predict used car selling prices using Machine Learning",
    version="1.3",
)


# Load ML model
MODEL_NAME = "best_car_price_model.pkl"

MODEL_PATH = next(
    (p for p in (BASE_DIR / "src" / MODEL_NAME, BASE_DIR / MODEL_NAME) if p.exists()),
    BASE_DIR / "src" / MODEL_NAME,
)

model = joblib.load(MODEL_PATH)

ERROR_PCT = 0.18


class CarDetails(BaseModel):
    km_driven: float = Field(gt=0)
    fuel: str
    seller_type: str
    transmission: str
    owner: str
    mileage: float = Field(gt=0)
    engine: float = Field(gt=0)
    max_power: float = Field(gt=0)
    seats: float = Field(gt=0)
    torque_nm: float = Field(gt=0)
    car_age: int = Field(ge=0)
    brand: str
    mileage_unit: str


@app.get("/")
def home():
    return {
        "message": "Welcome to Used Car Price Prediction API",
        "status": "Running"
    }


@app.post("/predict")
def predict_price(car: CarDetails):

    input_data = pd.DataFrame([car.model_dump()])

    prediction = float(model.predict(input_data)[0])

    record = car.model_dump()
    record["predicted_price"] = round(prediction, 2)

    saved_to_history = False

    if supabase is not None:
        try:
            supabase.table("prediction_history").insert(record).execute()
            saved_to_history = True

        except Exception as e:
            print("Supabase database error:", e)

    return {
        "predicted_selling_price": round(prediction, 2),
        "error_pct": ERROR_PCT,
        "currency": "INR",
        "saved_to_history": saved_to_history
    }


# ---------------------------------------------------------
# Prediction History
# ---------------------------------------------------------
@app.get("/history")
def get_prediction_history():

    if supabase is None:
        raise HTTPException(
            status_code=503,
            detail="Database connection is not available."
        )

    try:
        response = (
            supabase.table("prediction_history")
            .select("*")
            .order("created_at", desc=True)
            .limit(50)
            .execute()
        )

        return {
            "total_records": len(response.data),
            "history": response.data
        }

    except Exception as e:
        print("Supabase history error:", e)

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve prediction history."
        )