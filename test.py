import os
from pathlib import Path
from dotenv import load_dotenv
import mlflow
import pandas as pd
import numpy as np

# Carrega as variáveis do .env para o ambiente
pasta_atual = Path(__file__).resolve().parent
load_dotenv(dotenv_path=pasta_atual/".env") 

id_modelo = os.getenv("ID_MODELO")

run_id = id_modelo
model_uri = f"runs:/{run_id}/modelo_pipeline"

# carrega o pipelie salvo
modelo_carregado = mlflow.pyfunc.load_model(model_uri)

# novos dados brutos 
novos_dados = pd.DataFrame({
    'idade': [28.0, np.nan, 52.0, 41.0, 19.0],
    'genero': ['Feminino', 'Masculino', np.nan, 'Feminino', 'Masculino'],
    'total_gasto': [150.50, 410.25, 95.00, 280.75, 512.30],
    'plano': ['Basico', 'Premium', 'Basico', 'Intermediario', 'Premium']
})

previsoes = modelo_carregado.predict(novos_dados)
print("Previsões:", previsoes)