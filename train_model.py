import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import sqlite3
import math
import os

DB_NAME = 'stocks.db'
LOOK_BACK = 60

print("--- Iniciando Treinamento via SQLite ---")

if not os.path.exists(DB_NAME):
    raise FileNotFoundError("Banco de dados não encontrado. Rode download_data.py primeiro.")

conn = sqlite3.connect(DB_NAME)
query = "SELECT close FROM stock_history ORDER BY Date ASC"
df = pd.read_sql(query, conn)
conn.close()

dataset = df.values
training_data_len = math.ceil(len(dataset) * 0.8)

print(f"Dados carregados do DB. Total: {len(dataset)}")

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

train_data = scaled_data[0:training_data_len, :]
x_train = []
y_train = []

for i in range(LOOK_BACK, len(train_data)):
    x_train.append(train_data[i-LOOK_BACK:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

print("Treinando LSTM...")
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(Dropout(0.2))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(x_train, y_train, batch_size=32, epochs=10, verbose=1)

if not os.path.exists('model'):
    os.makedirs('model')

model.save('model/lstm_model.keras')
joblib.dump(scaler, 'model/scaler.pkl')

print("Modelo treinado e salvo com sucesso.")