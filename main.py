
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Klasifikasi Customer Churn",
    description="API untuk klasifikasi pelanggan telekomunikasi"
)

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
model = joblib.load(MODEL_PATH)


class DataPelanggan(BaseModel):
    tenure: int = Field(ge=0, le=100)
    Contract: str
    InternetService: str
    MonthlyCharges: float = Field(ge=0)
    TechSupport: str


@app.get("/")
def home():
    return {"pesan": "API Customer Churn berjalan"}


@app.get("/health")
def health():
    return {"status": "API berjalan"}


@app.post("/predict")
def predict(data: DataPelanggan):
    df = pd.DataFrame([data.model_dump()])

    hasil = int(model.predict(df)[0])
    probabilitas = model.predict_proba(df)[0][1]

    return {
        "hasil_klasifikasi": (
            "Churn (Berhenti Berlangganan)"
            if hasil == 1
            else "Tidak Churn (Tetap Berlangganan)"
        ),
        "kode": hasil,
        "probabilitas_churn": round(float(probabilitas), 4)
    }
