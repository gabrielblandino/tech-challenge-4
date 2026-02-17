import yfinance as yf
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import math
import os

TICKER = 'PETR4.SA'
START_DATE = '2018-01-01'
END_DATE = '2025-02-15' # Ajuste conforme a data atual
LOOK_BACK = 60 # Quantidade de dias passados para prever o próximo

print(f"Iniciando coleta de dados para {TICKER}")

# 1. Coleta de Dados
df = yf.download(TICKER, start=START_DATE, end=END_DATE)

if isinstance(df.columns, pd.MultiIndex):
    df = df.xs('Close', axis=1, level=0)
else:
    df = df[['Close']]

# Garantir que não tem valores nulos
df = df.dropna()
dataset = df.values
training_data_len = math.ceil(len(dataset) * 0.8)

print(f"Dados coletados. Total de registros: {len(dataset)}")

# 2. Pré-processamento
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Criação dos datasets de treino
train_data = scaled_data[0:training_data_len, :]
x_train = []
y_train = []

for i in range(LOOK_BACK, len(train_data)):
    x_train.append(train_data[i-LOOK_BACK:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# 3. Construção do modelo
print("Construindo e treinando modelo")
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(Dropout(0.2))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# Treinamento
model.fit(x_train, y_train, batch_size=32, epochs=20, verbose=1)

# avaliação do modelo
print("Avaliando o modelo...")
test_data = scaled_data[training_data_len - LOOK_BACK:, :]
x_test = []
y_test = dataset[training_data_len:, :]

for i in range(LOOK_BACK, len(test_data)):
    x_test.append(test_data[i-LOOK_BACK:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

# Calculo das metricas
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100

print(f"\n--- Resultados da Avaliação ---")
print(f"MAE (Erro Médio Absoluto): {mae:.4f}")
print(f"RMSE (Raiz do Erro Quadrático Médio): {rmse:.4f}")
print(f"MAPE (Erro Percentual Absoluto Médio): {mape:.4f}%")

# salvamento do Modelo e Escalador
print("\nSalvando artefatos")
if not os.path.exists('model'):
    os.makedirs('model')

model.save('model/lstm_model.keras')
joblib.dump(scaler, 'model/scaler.pkl')

print("Processo concluído com sucesso. Modelo e Scaler salvos na pasta 'model/'.")