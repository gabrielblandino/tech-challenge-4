from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import joblib
import sqlite3
import os
from typing import List
import time

app = FastAPI(title="API Previsão PETR4 (Offline Mode)")

@app.middleware("http")
async def log_response_time(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    
    # Adiciona o tempo de processamento no header da resposta
    response.headers["X-Process-Time"] = str(process_time)
    
    print(f"Log de Monitoramento: Rota {request.url.path} processada em {process_time:.4f} segundos")
    return response

# Globais
model = None
scaler = None
LOOK_BACK = 60
DB_NAME = 'stocks.db'
TICKER = 'PETR4.SA'

class PredictionInput(BaseModel):
    historical_data: List[float] = None 

@app.on_event("startup")
def load_artifacts():
    global model, scaler
    try:
        model = tf.keras.models.load_model('model/lstm_model.keras')
        scaler = joblib.load('model/scaler.pkl')
        print("Modelo carregado.")
    except Exception as e:
        print(f"Erro fatal: {e}")

@app.post("/predict")
def predict_stock(input_data: PredictionInput):
    data_to_predict = []

    if not input_data.historical_data:
        try:
            if not os.path.exists(DB_NAME):
                 raise HTTPException(status_code=500, detail="Banco de dados não encontrado.")
            
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            cursor.execute(f"SELECT close FROM stock_history ORDER BY Date DESC LIMIT {LOOK_BACK}")
            rows = cursor.fetchall()
            conn.close()

            if len(rows) < LOOK_BACK:
                 raise HTTPException(status_code=400, detail="Dados insuficientes no banco.")

            vals = [r[0] for r in rows]
            vals.reverse()
            
            data_to_predict = np.array(vals).reshape(-1, 1)
            
        except Exception as e:
             raise HTTPException(status_code=500, detail=f"Erro no banco de dados: {str(e)}")

    else:
        if len(input_data.historical_data) != LOOK_BACK:
             raise HTTPException(status_code=400, detail=f"Envie {LOOK_BACK} valores.")
        data_to_predict = np.array(input_data.historical_data).reshape(-1, 1)

    try:
        scaled_data = scaler.transform(data_to_predict)
        x_input = np.reshape(scaled_data, (1, LOOK_BACK, 1))
        prediction = model.predict(x_input)
        predicted_price = scaler.inverse_transform(prediction)
        
        return {
            "ticker": TICKER,
            "predicted_next_close_price": float(predicted_price[0][0]),
            "source": "database_automatic" if not input_data.historical_data else "manual_input"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na inferência: {str(e)}")