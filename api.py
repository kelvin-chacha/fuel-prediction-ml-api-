import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="Fuel Prediction ML API (Self-Learning)")

MODEL_PATH = 'fuel_model.pkl'
FEEDBACK_FILE = 'new_trips.csv'

# Hifadhi model na muda ilipotengenezwa
current_model = joblib.load(MODEL_PATH)
last_loaded_time = os.path.getmtime(MODEL_PATH)

def get_latest_model():
    global current_model, last_loaded_time
    latest_time = os.path.getmtime(MODEL_PATH)
    if latest_time > last_loaded_time:
        current_model = joblib.load(MODEL_PATH)
        last_loaded_time = latest_time
        print("🔄 [AUTO-RELOAD] Model mpya imepakiwa kwenye API!")
    return current_model

class SafariInput(BaseModel):
    umbali_km: float = Field(..., gt=0, le=500)
    uzito_tani: float = Field(..., ge=0, le=10)
    mwendokasi_wastani: float = Field(..., gt=0, le=120)
    aina_ya_barabara: str

    @field_validator('aina_ya_barabara')
    @classmethod
    def safisha_barabara(cls, v: str) -> str:
        clean = v.strip().lower()
        if clean not in ['lami', 'vumbi']:
            raise ValueError("Aina ya barabara lazima iwe 'lami' au 'vumbi'")
        return clean

class SafariActual(SafariInput):
    mafuta_halisi_lita: float = Field(..., gt=0)

@app.post("/predict-fuel")
def tabiri_mafuta(safari: SafariInput):
    model = get_latest_model()
    df = pd.DataFrame([safari.model_dump()])
    lita = float(model.predict(df)[0])
    return {
        "status": "success",
        "utabiri": {
            "mafuta_lita": round(lita, 2),
            "makadirio_gharama_tsh": round(lita * 3150, 2)
        }
    }

@app.post("/record-actual")
def hifadhi_safari_halisi(data: SafariActual):
    # Hapa ndipo mfumo unakusanya uzoefu mpya kutoka kwa watumiaji
    df_new = pd.DataFrame([{
        'umbali_km': data.umbali_km,
        'uzito_tani': data.uzito_tani,
        'mwendokasi_wastani': data.mwendokasi_wastani,
        'aina_ya_barabara': data.aina_ya_barabara,
        'mafuta_lita': data.mafuta_halisi_lita
    }])
    
    file_exists = os.path.isfile(FEEDBACK_FILE)
    df_new.to_csv(FEEDBACK_FILE, mode='a', header=not file_exists, index=False)
    return {"status": "saved", "message": "Data mpya imehifadhiwa kwa ajili ya mafunzo yajayo!"}
