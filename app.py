import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load data
@st.cache_data
def load_data():
    data = pd.read_csv('data.csv')
    return data

data = load_data()

# Prepare data
X = data[['age', 'income', 'browsing_time', 'previous_purchases']]
y = data['purchase']

# Train model
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy

model, accuracy = train_model(X, y)

# Streamlit app
st.title("🛒 Previsão de Comportamento de Compra no Varejo")
st.markdown("**Bem-vindo ao nosso aplicativo de Machine Learning para prever se um cliente fará uma compra baseada em suas características.**")

st.sidebar.header("📊 Insira os Dados do Cliente")
age = st.sidebar.slider("Idade", 18, 65, 30)
income = st.sidebar.number_input("Renda Anual (em milhares)", 20, 100, 50)
browsing_time = st.sidebar.slider("Tempo de Navegação (minutos)", 1, 60, 15)
previous_purchases = st.sidebar.slider("Compras Anteriores", 0, 20, 5)

# Predict
input_data = np.array([[age, income, browsing_time, previous_purchases]])
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

st.header("🔮 Resultado da Previsão")
if prediction == 1:
    st.success(f"O cliente provavelmente fará uma compra! Probabilidade: {probability:.2f}")
else:
    st.warning(f"O cliente provavelmente não fará uma compra. Probabilidade: {probability:.2f}")

# Model accuracy
st.metric("Acurácia do Modelo", f"{accuracy:.2f}")

# Feature importance plot
st.header("📈 Importância das Características")
feature_importance = pd.DataFrame({
    'Característica': X.columns,
    'Importância': np.abs(model.coef_[0])
})
st.bar_chart(feature_importance.set_index('Característica'))

# Data preview
st.header("👀 Prévia dos Dados")
st.dataframe(data.head())