TECH CHALLENGE FASE 4 - MACHINE LEARNING ENGINEERING

DESCRICAO DO PROJETO
Este projeto utiliza Redes Neurais Recorrentes (LSTM) para prever o preco de fechamento das acoes da Petrobras (PETR4.SA). O sistema realiza a coleta de dados, treinamento do modelo e disponibiliza uma API REST para consultas.

ARQUITETURA
Modelo: LSTM (Long Short Term Memory)
Entrada: Sequencia dos ultimos 60 dias de precos de fechamento
Metricas de Avaliacao: MAE, RMSE e MAPE

ESTRUTURA DE ARQUIVOS
app.py: Codigo da API FastAPI
train_model.py: Script para coleta de dados, treinamento e avaliacao
Dockerfile: Arquivo para criacao da imagem Docker
requirements.txt: Lista de dependencias do Python

COMO RODAR COM DOCKER (RECOMENDADO)
Execute os comandos abaixo no terminal, dentro da pasta do projeto:

Construir a imagem (o treinamento ocorre automaticamente nesta etapa):
docker build -t tech-challenge-4 .

Iniciar o container:
docker run -p 8000:8000 tech-challenge-4

A API estara disponivel em: http://localhost:8000

COMO RODAR LOCALMENTE
Necessario Python entre as versoes 3.9 e 3.11.

Instalar dependencias:
pip install -r requirements.txt

Treinar o modelo:
python train_model.py

Iniciar a API:
uvicorn app:app --reload

COMO USAR A API
Acesse a documentacao interativa em: http://localhost:8000/docs

Endpoint Principal: POST /predict
Opcao 1 (Automatico): Envie um JSON vazio {} para a API buscar os dados mais recentes da PETR4 no Yahoo Finance.
Opcao 2 (Manual): Envie um JSON com uma lista de 60 valores historicos de fechamento.