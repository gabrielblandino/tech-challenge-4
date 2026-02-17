from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import joblib
import yfinance as yf
from typing import List
import pandas as pd

# Inicializar app
app = FastAPI(title="API Previsão de Ações PETR4", description="Tech Challenge Fase 4")

model = None
scaler = None
LOOK_BACK = 60
TICKER = 'PETR4.SA'

class PredictionInput(BaseModel):
    historical_data: List[float] = None 

@app.on_event("startup")
def load_artifacts():
    global model, scaler
    try:
        # Carrega o modelo e o scaler salvos pelo script de treinamento
        model = tf.keras.models.load_model('model/lstm_model.keras')
        scaler = joblib.load('model/scaler.pkl')
        print("Modelo e Scaler carregados com sucesso.")
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")

@app.get("/")
def home():
    return {"message": "API de Previsão de Ações (PETR4) está online."}

@app.post("/predict")
def predict_stock(input_data: PredictionInput):
    global model, scaler
    
    data_to_predict = []

    if not input_data.historical_data:
        try:
            df = yf.download(TICKER, period='3mo') # Pega 3 meses para garantir 60 dias úteis
            if isinstance(df.columns, pd.MultiIndex):
                df = df.xs('Close', axis=1, level=0)
            else:
                df = df[['Close']]
            
            last_60_days = df.values[-LOOK_BACK:]
            if len(last_60_days) < LOOK_BACK:
                raise HTTPException(status_code=400, detail="Dados históricos insuficientes no Yahoo Finance.")
            
            data_to_predict = last_60_days
        except Exception as e:
             raise HTTPException(status_code=500, detail=f"Erro ao buscar dados do Yahoo Finance: {str(e)}")
    else:
        if len(input_data.historical_data) != LOOK_BACK:
             raise HTTPException(status_code=400, detail=f"É necessário fornecer exatamente {LOOK_BACK} dias de dados históricos.")
        data_to_predict = np.array(input_data.historical_data).reshape(-1, 1)

    try:
        # Pré-processamento
        scaled_data = scaler.transform(data_to_predict)
        
        # Reshape para o formato do LSTM (1, 60, 1)
        x_input = np.reshape(scaled_data, (1, LOOK_BACK, 1))
        
        # Previsão
        prediction = model.predict(x_input)
        
        predicted_price = scaler.inverse_transform(prediction)
        
        return {
            "ticker": TICKER,
            "predicted_next_close_price": float(predicted_price[0][0])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na inferência: {str(e)}")