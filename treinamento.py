
# 1. Importando as ferramentas necessárias

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib
import os


# 2. Carregando a base de dados

iris = load_iris()

X = iris.data
y = iris.target


# 3. Separando os dados em treinamento e teste

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Criando nossa rede neural

rede_neural = Pipeline([
    ("normalizacao", StandardScaler()),

    ("rede", MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42
    ))
])


# 5. Treinando a rede neural

print("Iniciando o treinamento...")

rede_neural.fit(X_treino, y_treino)

print("Treinamento concluido!")


# 6. Testando a rede neural

previsoes = rede_neural.predict(X_teste)

acuracia = accuracy_score(y_teste, previsoes)

print("\nResultado do teste:")
print(f"Acuracia: {acuracia * 100:.2f}%")


# 7. Mostrando o desempenho por especie

print("\nRelatorio de classificacao:")

print(classification_report(
    y_teste,
    previsoes,
    target_names=iris.target_names
))


# 8. Mostrando os acertos e erros

print("Matriz de confusao:")
print(confusion_matrix(y_teste, previsoes))


# 9. Salvando o modelo treinado

os.makedirs("modelo", exist_ok=True)

joblib.dump(rede_neural, "modelo/rede_neural_iris.pkl")

print("\nModelo salvo com sucesso!")
