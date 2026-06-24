import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import kagglehub

# 1. Download do dataset via KaggleHub
path = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")

# 2. Carrega o arquivo de filmes
df = pd.read_csv(f"{path}/tmdb_5000_movies.csv")
df = df.dropna(subset=['overview']) # Limpeza

# 3. Carrega o modelo USE
model = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")

# 4. Gera os vetores (Embeddings)
print("Gerando vetores (isso pode demorar)...")
# No prepare_data.py, transforme os dados antes de gerar os embeddings:
df['search_text'] = df['title'] + " " + df['overview'] 
# E gere os embeddings usando essa nova coluna mais rica:
embeddings = model(df['search_text'].tolist()).numpy()

#embeddings = model(df['overview'].tolist()).numpy()

# 5. Salva para usar no app
np.save('movie_embeddings.npy', embeddings)
df.to_csv('processed_movies.csv', index=False)
print("Sucesso! Arquivos 'movie_embeddings.npy' e 'processed_movies.csv' criados.")