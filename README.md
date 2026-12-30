# Fuel Consumption Prediction ML API

An end-to-end Machine Learning microservice built with **Scikit-Learn** and **FastAPI** to predict vehicle fuel consumption (in liters) and trip cost estimates based on distance, cargo weight, average speed, and road surface type.

## Key Features
- **Hybrid Ensemble Model (`StackingRegressor`):** Combines `Ridge` regression and `RandomForestRegressor` to capture non-linear road/speed dynamics while preserving extrapolation capabilities.
- **Production Guardrails:** Input validation powered by **Pydantic** enforces strict domain boundaries (`distance <= 500 km`, `weight <= 10 tons`) to prevent out-of-distribution hallucinations.
- **Interactive API Docs:** Built-in Swagger UI (`/docs`) for immediate testing and integration.

## Setup & Installation

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the API server:**
   ```bash
   uvicorn api:app --reload
   ```

4. **Test the endpoint:**
   Open `http://127.0.0` in your browser and send a `POST` request to `/predict-fuel`.

## Example Request
```json
{
  "umbali_km": 350,
  "uzito_tani": 8.5,
  "mwendokasi_wastani": 80,
  "aina_ya_barabara": "vumbi"
}
```
