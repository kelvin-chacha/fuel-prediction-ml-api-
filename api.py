from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
import joblib
import pandas as pd

app = FastAPI(title="Fuel Prediction ML API (Production Safe)")
model = joblib.load('fuel_model.pkl')

class SafariInput(BaseModel):
    # HAPA NDIPO TUNAZUIA MODEL ISIDANGANYE (Mipaka ya data ilizosomea)
    umbali_km: float = Field(..., gt=0, le=500, description="Umbali lazima uwe kati ya 1 hadi 500 km")
    uzito_tani: float = Field(..., ge=0, le=10, description="Uzito lazima uwe kati ya 0 hadi 10 tani")
    mwendokasi_wastani: float = Field(..., gt=0, le=120, description="Kasi kati ya 1 hadi 120 km/h")
    aina_ya_barabara: str

    @field_validator('aina_ya_barabara')
    @classmethod
    def safisha_barabara(cls, v: str) -> str:
        clean = v.strip().lower()
        if clean not in ['lami', 'vumbi']:
            raise ValueError("Aina ya barabara lazima iwe 'lami' au 'vumbi'")
        return clean

@app.post("/predict-fuel")
def tabiri_mafuta(safari: SafariInput):
    df = pd.DataFrame([safari.model_dump()])
    lita = float(model.predict(df)[0])
    gharama_tsh = round(lita * 3150, 2)
    
    return {
        "status": "success",
        "utabiri": {
            "mafuta_lita": round(lita, 2),
            "makadirio_gharama_tsh": gharama_tsh
        }
    }
