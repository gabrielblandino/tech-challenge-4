FROM python:3.9-slim

WORKDIR /app

# Instala dependências do sistema necessárias para compilação e bibliotecas Python
RUN apt-get update && apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia os scripts para dentro do container
COPY train_model.py .
COPY app.py .

# Cria o diretório para salvar o modelo
RUN mkdir -p model

RUN python train_model.py

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]