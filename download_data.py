import yfinance as yf
import pandas as pd
import sqlite3
import os

TICKER = 'PETR4.SA'
DB_NAME = 'stocks.db'

def save_to_sqlite():
    print(f"--- Iniciando Download de {TICKER} ---")

    df = yf.download(TICKER, period="5y", interval="1d", progress=False, threads=False)

    if isinstance(df.columns, pd.MultiIndex):
        try:
            df = df.xs('Close', axis=1, level=0)
        except:
            df = df.iloc[:, 0:1] 
    elif 'Close' in df.columns:
        df = df[['Close']]
    else:
        df = df.iloc[:, 0:1]

    df.columns = ['close']
    df = df.dropna()

    df = df.reset_index()

    conn = sqlite3.connect(DB_NAME)

    df.to_sql('stock_history', conn, if_exists='replace', index=False)
    
    print(f"Sucesso! {len(df)} registros salvos em '{DB_NAME}'.")
    print(f"Última data coletada: {df.iloc[-1, 0]}")
    
    conn.close()

if __name__ == "__main__":
    save_to_sqlite()