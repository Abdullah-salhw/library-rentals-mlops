"""
Seoul Bike Rental Demand - Prediction API
==========================================

This Flask app loads the trained Random Forest model (model.pkl) and the
StandardScaler (scaler.pkl) produced by the notebook
"Bike_Rental_in_Korea_Project_Hail_2.ipynb" and exposes a REST API that
reproduces the exact same feature engineering pipeline used during training,
so a raw, human-readable input (temperature, humidity, date, etc.) can be
turned into a prediction of "Rented Bike Count".

IMPORTANT / READ THIS
----------------------
The notebook was not fully consistent about column names in a couple of
places (an encoding issue with "Temperature(deg C)" / "Dew point
temperature(deg C)" when the CSV was read with encoding="cp949", plus a
mismatch between "Solar_Rad" and "Solar_Radiation" in the later demo cells).
This app rebuilds the pipeline the "clean" way (proper renaming, no mangled
column names) and hard-codes the resulting feature order in FEATURE_COLUMNS
below, based on the order in which columns are created in the notebook:

    Hour, Temperature, Humidity, Wind_Speed, Visibility, Solar_Rad,
    Rainfall, Snowfall,
    Seasons_Spring, Seasons_Summer, Seasons_Winter,
    Holiday_No Holiday,
    Functioning_Day_Yes,
    Month, Day,
    Weekday_Mon, Weekday_Sat, Weekday_Sun, Weekday_Thu, Weekday_Tue, Weekday_Wed,
    Day_Type_Work

If your actual model.pkl / scaler.pkl were trained on a dataframe whose
column names/order differ from this list (for example if the encoding bug
was NOT fixed before training), the API will raise a clear error on the
first request telling you the expected vs. received feature count. In that
case, edit FEATURE_COLUMNS below to match your real X.columns order
(you can print `scaler.n_features_in_` and `model.feature_names_in_`,
if available, to check).
"""

import os
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bike_rental_api")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
SCALER_PATH = os.path.join(APP_DIR, "scaler.pkl")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model & scaler once at startup
# ---------------------------------------------------------------------------
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    logger.info("Model and scaler loaded successfully.")
except Exception as exc:  # noqa: BLE001
    model = None
    scaler = None
    logger.error("Failed to load model/scaler: %s", exc)

# ---------------------------------------------------------------------------
# Exact feature order expected by the model (see module docstring)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = [
    "Hour",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Visibility",
    "Solar_Rad",
    "Rainfall",
    "Snowfall",
    "Seasons_Spring",
    "Seasons_Summer",
    "Seasons_Winter",
    "Holiday_No Holiday",
    "Functioning_Day_Yes",
    "Month",
    "Day",
    "Weekday_Mon",
    "Weekday_Sat",
    "Weekday_Sun",
    "Weekday_Thu",
    "Weekday_Tue",
    "Weekday_Wed",
    "Day_Type_Work",
]

VALID_SEASONS = {"Winter", "Spring", "Summer", "Autumn"}
VALID_HOLIDAY = {"Holiday", "No Holiday"}
VALID_FUNCTIONING = {"Yes", "No"}
WEEKDAY_ABBR = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def build_feature_row(payload: dict) -> pd.DataFrame:
    """Turn a raw JSON payload into a single-row DataFrame matching
    FEATURE_COLUMNS, replicating the notebook's feature engineering."""

    required_numeric = [
        "hour",
        "temperature",
        "humidity",
        "wind_speed",
        "visibility",
        "solar_radiation",
        "rainfall",
        "snowfall",
    ]
    missing = [f for f in required_numeric if f not in payload]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    hour = int(payload["hour"])
    temperature = float(payload["temperature"])
    humidity = float(payload["humidity"])
    wind_speed = float(payload["wind_speed"])
    visibility = float(payload["visibility"])
    solar_radiation = float(payload["solar_radiation"])
    rainfall = float(payload["rainfall"])
    snowfall = float(payload["snowfall"])

    seasons = payload.get("seasons", "Summer")
    holiday = payload.get("holiday", "No Holiday")
    functioning_day = payload.get("functioning_day", "Yes")

    if seasons not in VALID_SEASONS:
        raise ValueError(f"'seasons' must be one of {sorted(VALID_SEASONS)}")
    if holiday not in VALID_HOLIDAY:
        raise ValueError(f"'holiday' must be one of {sorted(VALID_HOLIDAY)}")
    if functioning_day not in VALID_FUNCTIONING:
        raise ValueError(f"'functioning_day' must be one of {sorted(VALID_FUNCTIONING)}")

    # Date handling: either an explicit "date" (YYYY-MM-DD) or an explicit
    # "weekday" abbreviation (Mon..Sun) + "month"/"day" can be supplied.
    date_str = payload.get("date")
    if date_str:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        month, day = dt.month, dt.day
        weekday = dt.strftime("%a")
    else:
        month = int(payload.get("month", 1))
        day = int(payload.get("day", 1))
        weekday = payload.get("weekday", "Mon")

    if weekday not in WEEKDAY_ABBR:
        raise ValueError(f"'weekday' must be one of {WEEKDAY_ABBR}")

    # Day_Type: Leisure if Holiday or weekend, else Work
    if holiday == "Holiday" or weekday in ("Sat", "Sun"):
        day_type = "Leisure"
    else:
        day_type = "Work"

    row = {col: 0 for col in FEATURE_COLUMNS}
    row["Hour"] = hour
    row["Temperature"] = temperature
    row["Humidity"] = humidity
    row["Wind_Speed"] = wind_speed
    row["Visibility"] = visibility
    row["Solar_Rad"] = solar_radiation
    row["Rainfall"] = rainfall
    row["Snowfall"] = snowfall
    row["Month"] = month
    row["Day"] = day

    if seasons != "Autumn":  # Autumn is the dropped/reference category
        row[f"Seasons_{seasons}"] = 1
    if holiday != "Holiday":  # "Holiday" is the dropped/reference category
        row["Holiday_No Holiday"] = 1
    if functioning_day == "Yes":
        row["Functioning_Day_Yes"] = 1
    if weekday != "Fri":  # "Fri" is the dropped/reference category
        row[f"Weekday_{weekday}"] = 1
    if day_type == "Work":  # "Leisure" is the dropped/reference category
        row["Day_Type_Work"] = 1

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok" if model is not None and scaler is not None else "error",
            "model_loaded": model is not None,
            "scaler_loaded": scaler is not None,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or scaler is None:
        return jsonify({"error": "Model or scaler not loaded on the server."}), 500

    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    try:
        features_df = build_feature_row(payload)
    except (ValueError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400

    expected = getattr(scaler, "n_features_in_", features_df.shape[1])
    if features_df.shape[1] != expected:
        return (
            jsonify(
                {
                    "error": (
                        "Feature count mismatch between this API's pipeline and "
                        "the loaded scaler/model."
                    ),
                    "expected_features": int(expected),
                    "built_features": int(features_df.shape[1]),
                    "hint": (
                        "Edit FEATURE_COLUMNS in app.py to match the exact "
                        "X.columns used when the model was trained."
                    ),
                }
            ),
            500,
        )

    try:
        scaled = scaler.transform(features_df.values)
        prediction = model.predict(scaled)[0]
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    return jsonify(
        {
            "predicted_rented_bike_count": round(float(prediction), 2),
            "input_used": payload,
        }
    )


@app.route("/", methods=["GET"])
def index():
    return jsonify(
        {
            "service": "Seoul Bike Rental Demand Prediction API",
            "endpoints": {
                "GET /health": "Health check",
                "POST /predict": "Predict rented bike count. See README for payload format.",
            },
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
