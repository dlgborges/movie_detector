import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub

@st.cache_resource
def load_assets():
    model = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
    df = pd.read_csv('processed_movies.csv')
    embeddings = np.load('movie_embeddings.npy')
    return model, df, embeddings

model, df, embeddings = load_assets()

st.title("Localizador de Filmes Inteligente")
query = st.text_area("Descreva cenas, personagens, enredo ou sentimentos do filme:")

if st.button("Buscar"):
    if query:
        query_emb = model([query])
        # Similaridade de Cosseno
        query_norm = tf.math.l2_normalize(query_emb, axis=1)
        movie_norm = tf.math.l2_normalize(embeddings, axis=1)
        similarities = tf.reduce_sum(tf.multiply(query_norm, movie_norm), axis=1)
        
        top_indices = tf.argsort(similarities, direction='DESCENDING').numpy()[:3]
        scores = similarities.numpy()[top_indices]

        # Dentro do app.py, antes do if:
        st.write(f"Top 3 scores: {scores}") # Isso vai te mostrar se o Matrix está aparecendo com score baixo
        st.write(f"Top 3 títulos: {df.iloc[top_indices]['title'].tolist()}")

        if scores[0] > 0.4:
            st.write("### O filme mais provável é:")
            st.success(f"**{df.iloc[top_indices[0]]['title']}**")
            st.write(f"Sinopse: {df.iloc[top_indices[0]]['overview']}")
        else:
            st.warning("Não encontrei um match forte. Tente dar mais detalhes!")
            st.write("Candidatos próximos:")
            for idx in top_indices:
                st.write(f"- {df.iloc[idx]['title']}")
