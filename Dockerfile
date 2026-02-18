FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libxml2-dev \
    libxslt-dev \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY download_data.py .
COPY train_model.py .
COPY app.py .

RUN mkdir -p model

# PIPELINE DE EXECUÇÃO NO BUILD
RUN python download_data.py

RUN python train_model.py

RUN rm -rf ~/.cache/pip

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]