# Imagem base compatível com TensorFlow (Python 3.9)
FROM python:3.9-slim

# Diretório de trabalho no container
WORKDIR /app

# Instala dependências do sistema necessárias para compilação (se houver) e bibliotecas Python
RUN apt-get update && apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia os scripts para dentro do container
COPY train_model.py .
COPY app.py .

# Cria o diretório para salvar o modelo
RUN mkdir -p model

# --- PASSO CRUCIAL ---
# Executa o treinamento DENTRO do container para gerar o modelo 'lstm_model.keras'
# Isso evita o erro de versão do Python na sua máquina local (Windows)
RUN python train_model.py

# Expõe a porta da API
EXPOSE 8000

# Comando para iniciar a API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]