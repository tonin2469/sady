# Previsão de Comportamento de Compra no Varejo

Este é um aplicativo web de Machine Learning desenvolvido com Streamlit para prever se um cliente fará uma compra no varejo baseado em características como idade, renda, tempo de navegação e compras anteriores.

## Funcionalidades

- Interface intuitiva e bonita com Streamlit
- Modelo de Regressão Logística treinado em dados de exemplo
- Previsão em tempo real com probabilidade
- Visualização da importância das características
- Prévia dos dados utilizados

## Como Executar

1. Certifique-se de que o Python está instalado e as dependências estão instaladas via `pip install -r requirements.txt`.
2. Execute o aplicativo com: `streamlit run app.py`
3. Abra o navegador no endereço fornecido (geralmente http://localhost:8501).

## Dependências

- streamlit
- scikit-learn
- pandas
- numpy
- matplotlib

## Solução de Problemas

- Se houver erros de importação, verifique se todas as dependências estão instaladas.
- Para dados personalizados, substitua o arquivo `data.csv` com seus próprios dados, mantendo as colunas: age, income, browsing_time, previous_purchases, purchase.