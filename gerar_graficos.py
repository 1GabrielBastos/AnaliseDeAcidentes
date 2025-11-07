"""
Gerador de Gráficos e Estatísticas para o Sistema de Precificação
Cria visualizações interativas e exporta para a interface web
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import json
import os

# Configurar estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("GERANDO GRÁFICOS E ESTATÍSTICAS")
print("=" * 80)

# ==============================================================================
# 1. CARREGAR DADOS
# ==============================================================================

print("\n📂 Carregando dados...")

# Carregar dados
dfs = []
for mes in ['202508', '202509', '202510']:
    df = pd.read_csv(f'Tratados/{mes}/Vitimas_DadosAbertos_{mes}12.csv', sep=';')
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)
df['risco_grave'] = (df['qtde_obitos'] > 0).astype(int)

features = ['faixa_idade', 'genero', 'municipio', 'regiao', 'uf']
df_clean = df[features + ['risco_grave']].dropna()

X = df_clean[features]
y = df_clean['risco_grave']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Carregar modelo
modelo = joblib.load('Treinados/modelo_risco_seguro.pkl')

# Fazer predições
y_pred = modelo.predict(X_test)
y_pred_proba = modelo.predict_proba(X_test)[:, 1]

print("✓ Dados carregados!")

# Criar pasta para gráficos
os.makedirs('web_app/static/graficos', exist_ok=True)

# ==============================================================================
# 2. ESTATÍSTICAS GERAIS
# ==============================================================================

print("\n📊 Calculando estatísticas gerais...")

estatisticas = {
    'total_registros': len(df),
    'total_acidentes': df['num_acidente'].nunique(),
    'total_obitos': int(df['qtde_obitos'].sum()),
    'casos_graves': int((df['qtde_obitos'] > 0).sum()),
    'casos_leves': int((df['qtde_obitos'] == 0).sum()),
    'taxa_mortalidade': float(df['qtde_obitos'].sum() / len(df) * 100),
    'estados_unicos': int(df['uf'].nunique()),
    'municipios_unicos': int(df['municipio'].nunique()),
    'por_genero': {
        'masculino': int((df['genero'] == 'MASCULINO').sum()),
        'feminino': int((df['genero'] == 'FEMININO').sum())
    },
    'por_regiao': df['regiao'].value_counts().to_dict()
}

# Salvar estatísticas
with open('web_app/static/graficos/estatisticas.json', 'w') as f:
    json.dump(estatisticas, f, indent=2)

print("✓ Estatísticas salvas!")

# ==============================================================================
# 3. GRÁFICO: DISTRIBUIÇÃO DE RISCO POR REGIÃO
# ==============================================================================

print("\n📈 Gerando gráfico: Distribuição de Risco por Região...")

risco_regiao = df.groupby('regiao')['risco_grave'].agg(['sum', 'count', 'mean']).reset_index()
risco_regiao.columns = ['regiao', 'casos_graves', 'total', 'taxa']
risco_regiao['taxa'] = risco_regiao['taxa'] * 100

fig = go.Figure()

fig.add_trace(go.Bar(
    x=risco_regiao['regiao'],
    y=risco_regiao['casos_graves'],
    name='Casos Graves',
    marker_color='indianred',
    text=risco_regiao['casos_graves'],
    textposition='auto',
))

fig.update_layout(
    title='Distribuição de Casos Graves por Região',
    xaxis_title='Região',
    yaxis_title='Número de Casos Graves',
    template='plotly_white',
    height=500
)

fig.write_html('web_app/static/graficos/risco_regiao.html')
print("✓ Gráfico salvo: risco_regiao.html")

# ==============================================================================
# 4. GRÁFICO: TOP 10 ESTADOS MAIS PERIGOSOS
# ==============================================================================

print("\n📈 Gerando gráfico: Top 10 Estados Mais Perigosos...")

risco_uf = df.groupby('uf')['risco_grave'].agg(['sum', 'count', 'mean']).reset_index()
risco_uf.columns = ['uf', 'casos_graves', 'total', 'taxa']
risco_uf['taxa'] = risco_uf['taxa'] * 100
risco_uf = risco_uf.sort_values('taxa', ascending=False).head(10)

fig = go.Figure()

fig.add_trace(go.Bar(
    x=risco_uf['uf'],
    y=risco_uf['taxa'],
    name='Taxa de Risco (%)',
    marker_color='crimson',
    text=[f'{val:.2f}%' for val in risco_uf['taxa']],
    textposition='auto',
))

fig.update_layout(
    title='Top 10 Estados com Maior Taxa de Risco Grave',
    xaxis_title='Estado (UF)',
    yaxis_title='Taxa de Risco Grave (%)',
    template='plotly_white',
    height=500
)

fig.write_html('web_app/static/graficos/top10_estados.html')
print("✓ Gráfico salvo: top10_estados.html")

# ==============================================================================
# 5. GRÁFICO: DISTRIBUIÇÃO POR FAIXA ETÁRIA
# ==============================================================================

print("\n📈 Gerando gráfico: Distribuição por Faixa Etária...")

idade_ordem = [
    'ENTRE 18 E 24 ANOS', 'ENTRE 25 E 29 ANOS', 'ENTRE 30 E 34 ANOS',
    'ENTRE 35 E 39 ANOS', 'ENTRE 40 E 44 ANOS', 'ENTRE 45 E 49 ANOS',
    'ENTRE 50 E 54 ANOS', 'ENTRE 55 E 59 ANOS', 'ENTRE 60 E 64 ANOS',
    'ACIMA DE 64 ANOS'
]

risco_idade = df.groupby('faixa_idade')['risco_grave'].agg(['sum', 'count']).reset_index()
risco_idade.columns = ['faixa_idade', 'casos_graves', 'total']
risco_idade['casos_leves'] = risco_idade['total'] - risco_idade['casos_graves']

# Ordenar
risco_idade['ordem'] = risco_idade['faixa_idade'].apply(lambda x: idade_ordem.index(x) if x in idade_ordem else 999)
risco_idade = risco_idade.sort_values('ordem')

fig = go.Figure()

fig.add_trace(go.Bar(
    name='Casos Leves',
    x=risco_idade['faixa_idade'],
    y=risco_idade['casos_leves'],
    marker_color='lightblue'
))

fig.add_trace(go.Bar(
    name='Casos Graves',
    x=risco_idade['faixa_idade'],
    y=risco_idade['casos_graves'],
    marker_color='indianred'
))

fig.update_layout(
    barmode='stack',
    title='Distribuição de Acidentes por Faixa Etária',
    xaxis_title='Faixa Etária',
    yaxis_title='Quantidade de Casos',
    template='plotly_white',
    height=500,
    xaxis_tickangle=-45
)

fig.write_html('web_app/static/graficos/distribuicao_idade.html')
print("✓ Gráfico salvo: distribuicao_idade.html")

# ==============================================================================
# 6. GRÁFICO: DISTRIBUIÇÃO POR GÊNERO
# ==============================================================================

print("\n📈 Gerando gráfico: Distribuição por Gênero...")

risco_genero = df.groupby('genero')['risco_grave'].agg(['sum', 'count']).reset_index()
risco_genero.columns = ['genero', 'casos_graves', 'total']
risco_genero['taxa'] = risco_genero['casos_graves'] / risco_genero['total'] * 100

fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=('Distribuição Total', 'Taxa de Risco Grave (%)'),
    specs=[[{'type': 'pie'}, {'type': 'bar'}]]
)

# Pizza
fig.add_trace(
    go.Pie(
        labels=risco_genero['genero'],
        values=risco_genero['total'],
        hole=0.3,
        marker_colors=['lightblue', 'pink']
    ),
    row=1, col=1
)

# Barra
fig.add_trace(
    go.Bar(
        x=risco_genero['genero'],
        y=risco_genero['taxa'],
        marker_color=['steelblue', 'lightcoral'],
        text=[f'{val:.2f}%' for val in risco_genero['taxa']],
        textposition='auto'
    ),
    row=1, col=2
)

fig.update_layout(
    title_text='Análise por Gênero',
    template='plotly_white',
    height=500
)

fig.write_html('web_app/static/graficos/analise_genero.html')
print("✓ Gráfico salvo: analise_genero.html")

# ==============================================================================
# 7. GRÁFICO: CURVA ROC
# ==============================================================================

print("\n📈 Gerando gráfico: Curva ROC...")

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
from sklearn.metrics import roc_auc_score
roc_auc = roc_auc_score(y_test, y_pred_proba)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=fpr,
    y=tpr,
    mode='lines',
    name=f'ROC Curve (AUC = {roc_auc:.4f})',
    line=dict(color='darkorange', width=2)
))

fig.add_trace(go.Scatter(
    x=[0, 1],
    y=[0, 1],
    mode='lines',
    name='Random Classifier',
    line=dict(color='navy', width=2, dash='dash')
))

fig.update_layout(
    title='Receiver Operating Characteristic (ROC) Curve',
    xaxis_title='False Positive Rate',
    yaxis_title='True Positive Rate',
    template='plotly_white',
    height=500,
    showlegend=True
)

fig.write_html('web_app/static/graficos/curva_roc.html')
print("✓ Gráfico salvo: curva_roc.html")

# ==============================================================================
# 8. GRÁFICO: MATRIZ DE CONFUSÃO
# ==============================================================================

print("\n📈 Gerando gráfico: Matriz de Confusão...")

cm = confusion_matrix(y_test, y_pred)

fig = go.Figure(data=go.Heatmap(
    z=cm,
    x=['Previsto: Baixo', 'Previsto: Grave'],
    y=['Real: Baixo', 'Real: Grave'],
    text=cm,
    texttemplate='%{text}',
    textfont={"size": 20},
    colorscale='RdYlGn_r',
    showscale=True
))

fig.update_layout(
    title='Matriz de Confusão do Modelo',
    template='plotly_white',
    height=500,
    xaxis_title='Predição',
    yaxis_title='Valor Real'
)

fig.write_html('web_app/static/graficos/matriz_confusao.html')
print("✓ Gráfico salvo: matriz_confusao.html")

# ==============================================================================
# 9. GRÁFICO: DISTRIBUIÇÃO DE PROBABILIDADES
# ==============================================================================

print("\n📈 Gerando gráfico: Distribuição de Probabilidades...")

df_probs = pd.DataFrame({
    'probabilidade': y_pred_proba,
    'classe_real': y_test.values
})

fig = go.Figure()

for classe, cor, nome in [(0, 'blue', 'Risco Baixo'), (1, 'red', 'Risco Grave')]:
    dados = df_probs[df_probs['classe_real'] == classe]['probabilidade']
    fig.add_trace(go.Histogram(
        x=dados,
        name=nome,
        opacity=0.7,
        marker_color=cor,
        nbinsx=50
    ))

fig.update_layout(
    title='Distribuição de Probabilidades Preditas',
    xaxis_title='Probabilidade de Risco Grave',
    yaxis_title='Frequência',
    template='plotly_white',
    height=500,
    barmode='overlay'
)

fig.write_html('web_app/static/graficos/distribuicao_probabilidades.html')
print("✓ Gráfico salvo: distribuicao_probabilidades.html")

# ==============================================================================
# 10. GRÁFICO: TOP 15 MUNICÍPIOS MAIS PERIGOSOS
# ==============================================================================

print("\n📈 Gerando gráfico: Top 15 Municípios Mais Perigosos...")

risco_municipio = df.groupby('municipio')['risco_grave'].agg(['sum', 'count']).reset_index()
risco_municipio.columns = ['municipio', 'casos_graves', 'total']
risco_municipio = risco_municipio[risco_municipio['total'] >= 100]  # Filtrar municípios com dados suficientes
risco_municipio['taxa'] = risco_municipio['casos_graves'] / risco_municipio['total'] * 100
risco_municipio = risco_municipio.sort_values('taxa', ascending=False).head(15)

fig = go.Figure()

fig.add_trace(go.Bar(
    x=risco_municipio['taxa'],
    y=risco_municipio['municipio'],
    orientation='h',
    marker_color='crimson',
    text=[f'{val:.2f}%' for val in risco_municipio['taxa']],
    textposition='auto'
))

fig.update_layout(
    title='Top 15 Municípios com Maior Taxa de Risco Grave',
    xaxis_title='Taxa de Risco Grave (%)',
    yaxis_title='Município',
    template='plotly_white',
    height=600
)

fig.write_html('web_app/static/graficos/top15_municipios.html')
print("✓ Gráfico salvo: top15_municipios.html")

# ==============================================================================
# 11. GRÁFICO: IMPORTÂNCIA DAS FEATURES
# ==============================================================================

print("\n📈 Gerando gráfico: Importância das Features...")

try:
    classifier = modelo.named_steps['classifier']
    preprocessor = modelo.named_steps['preprocessor']
    
    feature_names = ['faixa_idade']
    onehot_encoder = preprocessor.named_transformers_['nom'].named_steps['onehot']
    onehot_features = onehot_encoder.get_feature_names_out(['genero', 'municipio', 'regiao', 'uf'])
    feature_names.extend(onehot_features)
    
    importances = classifier.feature_importances_
    
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importancia': importances * 100
    }).sort_values('Importancia', ascending=False).head(20)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=feature_importance_df['Importancia'],
        y=feature_importance_df['Feature'],
        orientation='h',
        marker_color='steelblue',
        text=[f'{val:.2f}%' for val in feature_importance_df['Importancia']],
        textposition='auto'
    ))
    
    fig.update_layout(
        title='Top 20 Features Mais Importantes do Modelo',
        xaxis_title='Importância (%)',
        yaxis_title='Feature',
        template='plotly_white',
        height=700
    )
    
    fig.write_html('web_app/static/graficos/importancia_features.html')
    print("✓ Gráfico salvo: importancia_features.html")
    
except Exception as e:
    print(f"⚠️ Erro ao gerar gráfico de importância: {e}")

# ==============================================================================
# 12. DADOS SUSEP
# ==============================================================================

print("\n📈 Gerando gráfico: Dados SUSEP...")

df_susep = pd.read_excel('Sinistro_Carros/SUSESP_MARCAS_SINISTROS_ROUBOSeFURTOS.xlsx', sheet_name='Planilha2')

# Top 15 veículos mais roubados
top_roubados = df_susep.nlargest(15, '(*) Índice de Roubos/Furtos (%)')

fig = go.Figure()

fig.add_trace(go.Bar(
    x=top_roubados['(*) Índice de Roubos/Furtos (%)'],
    y=top_roubados['Modelo'],
    orientation='h',
    marker_color='darkred',
    text=[f'{val:.2f}%' for val in top_roubados['(*) Índice de Roubos/Furtos (%)']],
    textposition='auto'
))

fig.update_layout(
    title='Top 15 Veículos Mais Roubados/Furtados (SUSEP)',
    xaxis_title='Índice de Roubo/Furto (%)',
    yaxis_title='Modelo do Veículo',
    template='plotly_white',
    height=600
)

fig.write_html('web_app/static/graficos/top_roubados_susep.html')
print("✓ Gráfico salvo: top_roubados_susep.html")

# ==============================================================================
# 13. RESUMO PARA WEB
# ==============================================================================

print("\n📝 Gerando resumo para web...")

resumo = {
    'graficos': [
        {'id': 'risco_regiao', 'titulo': 'Risco por Região', 'arquivo': 'risco_regiao.html'},
        {'id': 'top10_estados', 'titulo': 'Top 10 Estados Perigosos', 'arquivo': 'top10_estados.html'},
        {'id': 'distribuicao_idade', 'titulo': 'Distribuição por Idade', 'arquivo': 'distribuicao_idade.html'},
        {'id': 'analise_genero', 'titulo': 'Análise por Gênero', 'arquivo': 'analise_genero.html'},
        {'id': 'curva_roc', 'titulo': 'Curva ROC', 'arquivo': 'curva_roc.html'},
        {'id': 'matriz_confusao', 'titulo': 'Matriz de Confusão', 'arquivo': 'matriz_confusao.html'},
        {'id': 'distribuicao_probabilidades', 'titulo': 'Distribuição de Probabilidades', 'arquivo': 'distribuicao_probabilidades.html'},
        {'id': 'top15_municipios', 'titulo': 'Top 15 Municípios Perigosos', 'arquivo': 'top15_municipios.html'},
        {'id': 'importancia_features', 'titulo': 'Importância das Features', 'arquivo': 'importancia_features.html'},
        {'id': 'top_roubados_susep', 'titulo': 'Veículos Mais Roubados', 'arquivo': 'top_roubados_susep.html'}
    ]
}

with open('web_app/static/graficos/resumo.json', 'w') as f:
    json.dump(resumo, f, indent=2)

print("\n" + "=" * 80)
print("✅ TODOS OS GRÁFICOS E ESTATÍSTICAS FORAM GERADOS!")
print("=" * 80)
print(f"\n📁 Arquivos salvos em: web_app/static/graficos/")
print(f"📊 Total de gráficos: {len(resumo['graficos'])}")
print()
