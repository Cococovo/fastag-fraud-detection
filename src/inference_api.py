# src/inference_api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
from src.utils import ALERT_THRESHOLD, save_alert

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models' / 'fastag_fraud_model.pkl'

app = FastAPI()

artifact = joblib.load(MODEL_PATH)
model = artifact['model']
FEATURES = artifact['features']

class Transaction(BaseModel):
    transaction_id: str
    tag_id: str
    timestamp: str
    amount: float
    time_since_last_tx: int
    tx_count_1h: int
    unique_plazas_7d: int
    mismatched_ocr: int
    velocity_kmph: int

@app.get('/health')
def health():
    return {'status': 'ok', 'model': str(MODEL_PATH.name)}

@app.post('/predict')
def predict(tx: Transaction):
    try:
        txd = tx.dict()
        df = pd.DataFrame([{k: txd[k] for k in FEATURES}])
        score = float(model.predict_proba(df)[0, 1])
        result = {'fraud_score': score, 'threshold': ALERT_THRESHOLD}

        if score >= ALERT_THRESHOLD:
            txd['fraud_score'] = score
            save_alert(txd)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
