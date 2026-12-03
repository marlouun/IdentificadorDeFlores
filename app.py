
import streamlit as st
import joblib
import numpy as np

# Configurando a pagina
st.set_page_config(
    page_title="Identificador de Flores",
    page_icon="🌸"
)

# Carregando a rede neural treinada
modelo = joblib.load("modelo/rede_neural_iris.pkl")

# Nomes das especies
especies = ["Setosa", "Versicolor", "Virginica"]

# Titulo da aplicacao
st.title("🌸 Identificador Inteligente de Flores")

st.write(
    "Informe as medidas da flor para descobrir "
    "qual especie a rede neural identifica."
)

# Campos de entrada
st.subheader("Caracteristicas da flor")

sepal_length = st.number_input(
    "Comprimento da sepala (cm)",
    min_value=0.0,
    value=5.1,
    step=0.1
)

sepal_width = st.number_input(
    "Largura da sepala (cm)",
    min_value=0.0,
    value=3.5,
    step=0.1
)

petal_length = st.number_input(
    "Comprimento da petala (cm)",
    min_value=0.0,
    value=1.4,
    step=0.1
)

petal_width = st.number_input(
    "Largura da petala (cm)",
    min_value=0.0,
    value=0.2,
    step=0.1
)

# Botao para realizar a classificacao
if st.button("Identificar especie"):

    # Organizando os dados de entrada
    dados = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    # Utilizando a rede neural treinada
    previsao = modelo.predict(dados)[0]

    # Obtendo as probabilidades
    probabilidades = modelo.predict_proba(dados)[0]

    # Mostrando o resultado
    st.success(
        f"Especie identificada: {especies[previsao]}"
    )

    st.subheader("Probabilidades estimadas")

    for i, especie in enumerate(especies):
        st.write(
            f"{especie}: {probabilidades[i] * 100:.2f}%"
        )
        st.progress(float(probabilidades[i]))

    st.caption(
        "Resultado estimado por uma rede neural treinada "
        "com a base de dados Iris."
    )
