TECH CHALLENGE FASE 4 - MACHINE LEARNING ENGINEERING

DESCRICAO DO PROJETO
Este projeto utiliza Redes Neurais Recorrentes (LSTM) para prever o preco de fechamento das acoes da Petrobras (PETR4.SA). O sistema realiza a coleta de dados, armazenamento em banco local (SQLite), treinamento do modelo e disponibiliza uma API REST para consultas.

ARQUITETURA
Modelo: LSTM (Long Short Term Memory)
Entrada: Sequencia dos ultimos 60 dias de precos de fechamento
Metricas de Avaliacao: MAE, RMSE e MAPE

ESTRUTURA DE ARQUIVOS
app.py: Codigo da API FastAPI (Inferencia)
download_data.py: Script que baixa dados do Yahoo Finance e salva em SQLite (stocks.db)
train_model.py: Script que le o banco de dados, treina o modelo e salva os artefatos (.keras e .pkl)
Dockerfile: Arquivo de orquestracao que executa o pipeline completo (Download -> Treino -> API)
requirements.txt: Lista de dependencias do Python

COMO RODAR COM DOCKER
Execute os comandos abaixo no terminal, dentro da pasta do projeto:

Construir a imagem (O download de dados e treinamento ocorrem automaticamente nesta etapa):
docker build -t tech-challenge-4 .

Iniciar o container:
docker run -p 8000:8000 tech-challenge-4

A API estara disponivel em: http://localhost:8000

COMO RODAR LOCALMENTE
Necessario Python entre as versoes 3.9 e 3.11.

Instalar dependencias:
pip install -r requirements.txt

Baixar os dados (Gera o arquivo stocks.db):
python download_data.py

Treinar o modelo (Gera a pasta model/):
python train_model.py

Iniciar a API:
uvicorn app:app --reload

COMO USAR A API
Acesse a documentacao interativa em: http://localhost:8000/docs

Endpoint Principal: POST /predict
Opcao 1 (Automatico - Database): Envie um JSON vazio {}. A API utilizara os 60 dias mais recentes armazenados no banco de dados local gerado durante o build.
Opcao 2 (Manual): Envie um JSON com uma lista de 60 valores historicos de fechamento.