# Databricks notebook source
# MAGIC %md
# MAGIC # Sistema de Classificação de Risco para Precificação de Seguros
# MAGIC ## Modelo de Machine Learning - Databricks Unity Catalog
# MAGIC 
# MAGIC **Autor:** Sistema de Precificação de Seguros  
# MAGIC **Data:** Novembro 2025  
# MAGIC **Plataforma:** Databricks com Unity Catalog

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📋 Configurações Iniciais

# COMMAND ----------

# Importações
import pandas as pd
import numpy as np
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, DateType
from pyspark.sql.functions import col, count, when, lit
import warnings
warnings.filterwarnings('ignore')

# Configurações do Unity Catalog
CATALOG = "workspace"
SCHEMA_DB = "default"
BASE_PATH = f"/Volumes/{CATALOG}/{SCHEMA_DB}/data"

print("=" * 80)
print("CONFIGURAÇÃO DO DATABRICKS")
print("=" * 80)
print(f"✓ Catalog: {CATALOG}")
print(f"✓ Schema: {SCHEMA_DB}")
print(f"✓ Base Path: {BASE_PATH}")
print("=" * 80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔍 ETAPA 1: Definir Schemas Explícitos

# COMMAND ----------

print("=" * 80)
print("ETAPA 1: Definindo Schemas Explícitos")
print("=" * 80)

# Schema para VÍTIMAS
schema_vitimas = StructType([
    StructField("faixa_idade", StringType(), True),
    StructField("genero", StringType(), True),
    StructField("municipio", StringType(), True),
    StructField("regiao", StringType(), True),
    StructField("uf", StringType(), True),
    StructField("qtde_obitos", IntegerType(), True),
    StructField("qtde_feridos_leves", IntegerType(), True),
    StructField("qtde_feridos_graves", IntegerType(), True),
    StructField("qtde_ilesos", IntegerType(), True)
])

# Schema para LOCALIDADE (se precisar usar depois)
schema_localidade = StructType([
    StructField("municipio", StringType(), True),
    StructField("uf", StringType(), True),
    StructField("regiao", StringType(), True),
    StructField("br", StringType(), True),
    StructField("km", StringType(), True),
    StructField("tipo_acidente", StringType(), True),
    StructField("classificacao_acidente", StringType(), True),
    StructField("fase_dia", StringType(), True),
    StructField("sentido_via", StringType(), True),
    StructField("condicao_metereologica", StringType(), True),
    StructField("tipo_pista", StringType(), True),
    StructField("tracado_via", StringType(), True),
    StructField("uso_solo", StringType(), True),
    StructField("ano", IntegerType(), True),
    StructField("mes", IntegerType(), True),
    StructField("dia_semana", StringType(), True),
    StructField("horario", StringType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True)
])

print("✓ Schema de Vítimas definido com 9 campos")
print("✓ Schema de Localidade definido com 19 campos")
print("\nCampos do Schema de Vítimas:")
for field in schema_vitimas.fields:
    print(f"  - {field.name}: {field.dataType}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📂 ETAPA 2: Carregar Dados de VÍTIMAS

# COMMAND ----------

print("=" * 80)
print("ETAPA 2: Carregando Dados de Vítimas")
print("=" * 80)

# Carregar dados do mês 09/2025
print("\n📂 Carregando 202509...")
df_vitimas_09 = spark.read.csv(
    f"{BASE_PATH}/Tratados/202509/Vitimas_DadosAbertos_20250912.csv",
    header=True,
    sep=";",
    encoding="utf-8",
    schema=schema_vitimas,
    inferSchema=False  # NÃO inferir tipos automaticamente
)
count_09 = df_vitimas_09.count()
print(f"✓ Registros 202509: {count_09:,}")

# Carregar dados do mês 10/2025
print("\n📂 Carregando 202510...")
df_vitimas_10 = spark.read.csv(
    f"{BASE_PATH}/Tratados/202510/Vitimas_DadosAbertos_20251012.csv",
    header=True,
    sep=";",
    encoding="utf-8",
    schema=schema_vitimas,
    inferSchema=False
)
count_10 = df_vitimas_10.count()
print(f"✓ Registros 202510: {count_10:,}")

# Unir os DataFrames
df_vitimas_spark = df_vitimas_09.union(df_vitimas_10)
total_registros = df_vitimas_spark.count()

print("\n" + "=" * 80)
print(f"✓ Dataset unificado criado com sucesso!")
print(f"  - Total de registros: {total_registros:,}")
print("=" * 80)

# Mostrar primeiras linhas
print("\nPrimeiras 5 linhas do dataset:")
df_vitimas_spark.show(5, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 ETAPA 3: Análise Exploratória (Spark)

# COMMAND ----------

print("=" * 80)
print("ETAPA 3: Análise Exploratória dos Dados")
print("=" * 80)

# Estatísticas básicas
print("\n📊 Estatísticas do Dataset:")
print(f"  - Total de registros: {df_vitimas_spark.count():,}")
print(f"  - Total de colunas: {len(df_vitimas_spark.columns)}")

# Contagem de valores nulos
print("\n📊 Valores Nulos por Coluna:")
for col_name in df_vitimas_spark.columns:
    null_count = df_vitimas_spark.filter(col(col_name).isNull()).count()
    null_pct = (null_count / total_registros) * 100
    print(f"  - {col_name}: {null_count:,} ({null_pct:.2f}%)")

# Distribuição por região
print("\n📊 Distribuição por Região:")
df_vitimas_spark.groupBy("regiao").count().orderBy("count", ascending=False).show()

# Distribuição por UF
print("\n📊 Top 10 Estados:")
df_vitimas_spark.groupBy("uf").count().orderBy("count", ascending=False).show(10)

# Distribuição por gênero
print("\n📊 Distribuição por Gênero:")
df_vitimas_spark.groupBy("genero").count().orderBy("count", ascending=False).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔄 ETAPA 4: Converter para Pandas e Criar Variável Alvo

# COMMAND ----------

print("=" * 80)
print("ETAPA 4: Convertendo para Pandas e Criando Target")
print("=" * 80)

# Converter para Pandas
print("\n🔄 Convertendo Spark DataFrame para Pandas...")
df = df_vitimas_spark.toPandas()
print(f"✓ DataFrame Pandas criado com {len(df):,} registros")

# Criar variável alvo: risco_grave
print("\n🎯 Criando variável alvo 'risco_grave'...")
df['risco_grave'] = (df['qtde_obitos'] > 0).astype(int)

print(f"\n✓ Variável alvo 'risco_grave' criada!")
print(f"\nDistribuição da variável alvo:")
print(df['risco_grave'].value_counts())
print(f"\nProporção:")
print(df['risco_grave'].value_counts(normalize=True))

# Verificar desbalanceamento
classe_minoritaria = df['risco_grave'].value_counts().min()
classe_majoritaria = df['risco_grave'].value_counts().max()
razao_desbalanceamento = classe_majoritaria / classe_minoritaria

print(f"\n⚠️  ALERTA: Razão de desbalanceamento = {razao_desbalanceamento:.2f}:1")
if razao_desbalanceamento > 10:
    print("   O dataset está MUITO desbalanceado! Usando class_weight='balanced'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔧 ETAPA 5: Preparar Features e Target

# COMMAND ----------

print("=" * 80)
print("ETAPA 5: Preparando Features e Target")
print("=" * 80)

# Definir features
features_categoricas_ordinais = ['faixa_idade']
features_categoricas_nominais = ['genero', 'municipio', 'regiao', 'uf']
features_numericas = []

features_para_usar = features_categoricas_ordinais + features_categoricas_nominais

print(f"\n✓ Features selecionadas: {features_para_usar}")

# Remover valores nulos
df_clean = df[features_para_usar + ['risco_grave']].dropna()
print(f"✓ Registros após remover valores faltantes: {len(df_clean):,}")

# Separar X e y
X = df_clean[features_para_usar]
y = df_clean['risco_grave']

print(f"\n✓ Shape de X (features): {X.shape}")
print(f"✓ Shape de y (target): {y.shape}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🛠️ ETAPA 6: Criar Pipeline de Pré-processamento

# COMMAND ----------

from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("=" * 80)
print("ETAPA 6: Criando Pipeline de Pré-processamento")
print("=" * 80)

transformers = []

# OrdinalEncoder para faixa_idade
if features_categoricas_ordinais:
    categorias_idade = [sorted(df[col].dropna().unique().tolist()) for col in features_categoricas_ordinais]
    ordinal_transformer = Pipeline(steps=[
        ('ordinal', OrdinalEncoder(categories=categorias_idade, handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    transformers.append(('ord', ordinal_transformer, features_categoricas_ordinais))
    print(f"✓ OrdinalEncoder configurado para: {features_categoricas_ordinais}")

# OneHotEncoder para features nominais
if features_categoricas_nominais:
    nominal_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    transformers.append(('nom', nominal_transformer, features_categoricas_nominais))
    print(f"✓ OneHotEncoder configurado para: {features_categoricas_nominais}")

# Criar ColumnTransformer
preprocessor = ColumnTransformer(transformers=transformers)
print("\n✓ Pipeline de pré-processamento criado com sucesso!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✂️ ETAPA 7: Dividir em Treino e Teste

# COMMAND ----------

from sklearn.model_selection import train_test_split

print("=" * 80)
print("ETAPA 7: Dividindo dados em Treino e Teste")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"✓ Divisão realizada!")
print(f"  - Treino: {len(X_train):,} registros ({len(X_train)/len(X)*100:.1f}%)")
print(f"  - Teste:  {len(X_test):,} registros ({len(X_test)/len(X)*100:.1f}%)")
print(f"\nDistribuição no conjunto de treino:")
print(y_train.value_counts())
print(f"\nDistribuição no conjunto de teste:")
print(y_test.value_counts())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🤖 ETAPA 8: Treinar o Modelo Random Forest

# COMMAND ----------

from sklearn.ensemble import RandomForestClassifier

print("=" * 80)
print("ETAPA 8: Criando e Treinando o Modelo")
print("=" * 80)

# Criar pipeline completo
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=50,
        min_samples_leaf=20,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=1
    ))
])

print("✓ Pipeline completo criado!")
print("\n🚀 Iniciando treinamento...")
print("-" * 80)

# Treinar modelo
model_pipeline.fit(X_train, y_train)

print("-" * 80)
print("✓ Modelo treinado com sucesso!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📈 ETAPA 9: Avaliar o Modelo

# COMMAND ----------

from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    f1_score
)

print("=" * 80)
print("ETAPA 9: Avaliando o Modelo")
print("=" * 80)

# Fazer predições
y_pred = model_pipeline.predict(X_test)
y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]

# Acurácia
accuracy = model_pipeline.score(X_test, y_test)
print(f"\n📊 Acurácia: {accuracy:.4f}")
print("⚠️  Nota: Acurácia pode ser enganosa em dados desbalanceados!\n")

# Classification Report
print("=" * 80)
print("CLASSIFICATION REPORT (Métricas Detalhadas)")
print("=" * 80)
print(classification_report(y_test, y_pred, target_names=['Risco Baixo', 'Risco Grave']))

# Confusion Matrix
print("=" * 80)
print("MATRIZ DE CONFUSÃO")
print("=" * 80)
cm = confusion_matrix(y_test, y_pred)
print("\n                Predito")
print("                Baixo  Grave")
print(f"Real  Baixo     {cm[0,0]:5d}  {cm[0,1]:5d}")
print(f"      Grave     {cm[1,0]:5d}  {cm[1,1]:5d}")

# ROC AUC Score
print("\n" + "=" * 80)
print("ROC AUC SCORE (Métrica Principal)")
print("=" * 80)
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"\n✓ ROC AUC Score: {roc_auc:.4f}")
print("\nInterpretação:")
print("  - 0.5: Modelo aleatório (ruim)")
print("  - 0.7-0.8: Modelo aceitável")
print("  - 0.8-0.9: Modelo bom")
print("  - 0.9+: Modelo excelente")

# F1-Score
f1 = f1_score(y_test, y_pred)
print(f"\n✓ F1-Score (classe positiva): {f1:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 ETAPA 10: Importância das Features

# COMMAND ----------

print("=" * 80)
print("ETAPA 10: Importância das Features")
print("=" * 80)

try:
    feature_names = []
    
    # Features ordinais
    if features_categoricas_ordinais:
        feature_names.extend(features_categoricas_ordinais)
    
    # Features one-hot encoded
    if features_categoricas_nominais:
        onehot_encoder = preprocessor.named_transformers_['nom'].named_steps['onehot']
        onehot_features = onehot_encoder.get_feature_names_out(features_categoricas_nominais)
        feature_names.extend(onehot_features)
    
    # Obter importâncias
    importances = model_pipeline.named_steps['classifier'].feature_importances_
    
    # Criar DataFrame
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 20 Features mais importantes:")
    print(feature_importance_df.head(20).to_string(index=False))
    
except Exception as e:
    print(f"⚠️  Erro ao extrair importância: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🧪 ETAPA 11: Exemplo de Predição

# COMMAND ----------

print("=" * 80)
print("ETAPA 11: Exemplo de Uso do Modelo")
print("=" * 80)

# Criar exemplo de cliente
exemplo_dados = {
    'faixa_idade': 'ENTRE 25 E 29 ANOS',
    'genero': 'MASCULINO',
    'municipio': 'SAO PAULO',
    'regiao': 'SUDESTE',
    'uf': 'SP'
}

exemplo_cliente = pd.DataFrame([exemplo_dados])[features_para_usar]

print("\n📋 Dados do cliente:")
print(exemplo_cliente)

# Fazer predição
predicao = model_pipeline.predict(exemplo_cliente)[0]
probabilidade = model_pipeline.predict_proba(exemplo_cliente)[0]

print(f"\n{'='*80}")
print("RESULTADO DA PREDIÇÃO")
print(f"{'='*80}")
print(f"\n✓ Classe predita: {'RISCO GRAVE ⚠️' if predicao == 1 else 'RISCO BAIXO ✓'}")
print(f"\n✓ Probabilidades:")
print(f"   - Risco Baixo:  {probabilidade[0]*100:.2f}%")
print(f"   - Risco Grave:  {probabilidade[1]*100:.2f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💾 ETAPA 12: Salvar o Modelo no DBFS

# COMMAND ----------

import joblib
import mlflow
import mlflow.sklearn
from datetime import datetime

print("=" * 80)
print("ETAPA 12: Salvando o Modelo")
print("=" * 80)

# Opção 1: Usar MLflow (RECOMENDADO para Databricks)
print("\n🔥 Salvando modelo com MLflow...")

# O MLflow usará o experimento padrão do notebook automaticamente
# Não precisa criar experimento manualmente

# Iniciar run do MLflow
with mlflow.start_run(run_name=f"modelo_risco_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
    
    # Logar parâmetros
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("test_size", 0.2)
    
    # Logar métricas
    mlflow.log_metric("roc_auc_score", roc_auc)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("total_registros_treino", len(X_train))
    mlflow.log_metric("total_registros_teste", len(X_test))
    
    # Criar assinatura do modelo (obrigatório para Unity Catalog)
    from mlflow.models import infer_signature
    
    # Inferir assinatura usando dados de exemplo
    exemplo_entrada = X_test.head(5)  # Usar 5 exemplos do teste
    exemplo_saida = model_pipeline.predict(exemplo_entrada)
    exemplo_proba = model_pipeline.predict_proba(exemplo_entrada)
    
    signature = infer_signature(exemplo_entrada, exemplo_proba)
    
    print("✓ Assinatura do modelo criada:")
    print(f"  - Input: {signature.inputs}")
    print(f"  - Output: {signature.outputs}")
    
    # Salvar o modelo COM assinatura
    mlflow.sklearn.log_model(
        model_pipeline,
        "modelo_risco_seguro",
        signature=signature,  # CRUCIAL: Adicionar assinatura
        registered_model_name="ModeloRiscoSeguro",
        input_example=exemplo_entrada  # Exemplo de entrada (opcional mas recomendado)
    )
    
    # Salvar features como artefato
    features_info = {
        'features': features_para_usar,
        'classes': ['Risco Baixo', 'Risco Grave']
    }
    
    # Salvar info em arquivo temporário do driver
    import tempfile
    import json
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(features_info, f, indent=2)
        temp_path = f.name
    
    mlflow.log_artifact(temp_path, "metadata")
    
    print(f"\n✓ Modelo registrado no MLflow como 'ModeloRiscoSeguro'")
    print(f"✓ Run ID: {mlflow.active_run().info.run_id}")
    print(f"✓ Modelo salvo COM assinatura (Unity Catalog compatível)")

print("\n" + "=" * 80)
print("✅ MODELO SALVO COM SUCESSO NO MLFLOW!")
print("=" * 80)
print("\n📋 Como acessar o modelo:")
print("  1. Vá para: Machine Learning > Experiments")
print("  2. Encontre o experimento deste notebook")
print("  3. Acesse a run e visualize o modelo registrado")
print("  4. O modelo está em: Models > ModeloRiscoSeguro")
print("\n💡 Use MLflow para carregar o modelo em produção (veja célula final)")
print("=" * 80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 ETAPA 13: Criar Visualizações

# COMMAND ----------

import plotly.express as px
import plotly.graph_objects as go

print("=" * 80)
print("ETAPA 13: Criando Visualizações")
print("=" * 80)

# 1. Distribuição de Risco por Região
print("\n📊 Criando gráfico de risco por região...")
risco_regiao = df.groupby('regiao')['risco_grave'].agg(['sum', 'count'])
risco_regiao['taxa_risco'] = (risco_regiao['sum'] / risco_regiao['count'] * 100)
risco_regiao = risco_regiao.reset_index()

fig1 = px.bar(
    risco_regiao, 
    x='regiao', 
    y='taxa_risco',
    title='Taxa de Risco Grave por Região',
    labels={'taxa_risco': 'Taxa de Risco (%)', 'regiao': 'Região'},
    color='taxa_risco',
    color_continuous_scale='Reds'
)
fig1.show()

# 2. Distribuição por Gênero
print("\n📊 Criando gráfico de distribuição por gênero...")
genero_dist = df['genero'].value_counts().reset_index()
genero_dist.columns = ['genero', 'count']

fig2 = px.pie(
    genero_dist,
    values='count',
    names='genero',
    title='Distribuição de Vítimas por Gênero'
)
fig2.show()

# 3. Top 10 Municípios com Maior Risco
print("\n📊 Criando gráfico dos municípios mais perigosos...")
risco_municipio = df.groupby('municipio')['risco_grave'].agg(['sum', 'count'])
risco_municipio = risco_municipio[risco_municipio['count'] >= 100]  # Pelo menos 100 registros
risco_municipio['taxa_risco'] = (risco_municipio['sum'] / risco_municipio['count'] * 100)
risco_municipio = risco_municipio.sort_values('taxa_risco', ascending=False).head(10).reset_index()

fig3 = px.bar(
    risco_municipio,
    x='taxa_risco',
    y='municipio',
    orientation='h',
    title='Top 10 Municípios com Maior Taxa de Risco Grave (mín. 100 registros)',
    labels={'taxa_risco': 'Taxa de Risco (%)', 'municipio': 'Município'},
    color='taxa_risco',
    color_continuous_scale='Oranges'
)
fig3.show()

print("\n✓ Visualizações criadas com sucesso!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ RESUMO FINAL

# COMMAND ----------

print("=" * 80)
print("PROCESSO COMPLETO! 🎉")
print("=" * 80)
print("\n📊 RESUMO DO MODELO:")
print(f"  - Total de registros processados: {len(df):,}")
print(f"  - Registros de treino: {len(X_train):,}")
print(f"  - Registros de teste: {len(X_test):,}")
print(f"  - ROC AUC Score: {roc_auc:.4f}")
print(f"  - F1-Score: {f1:.4f}")
print(f"  - Acurácia: {accuracy:.4f}")
print(f"\n💾 MODELO SALVO:")
print(f"  - MLflow Registry: ModeloRiscoSeguro")
print(f"  - Localização: Machine Learning > Models")
print(f"\n🚀 PRÓXIMOS PASSOS:")
print("  1. Acessar MLflow Models e visualizar o modelo registrado")
print("  2. Criar endpoint de serving para API REST")
print("  3. Integrar modelo com aplicação web")
print("  4. Configurar monitoramento de performance")
print("  5. Criar dashboard de visualização no Databricks SQL")
print("=" * 80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📝 COMO USAR O MODELO SALVO

# COMMAND ----------

print("""
============================================================================
MÉTODO 1: Carregar do MLflow (RECOMENDADO)
============================================================================

import mlflow

# Carregar modelo registrado
model_name = "ModeloRiscoSeguro"
model_version = 1  # ou "latest"

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.sklearn.load_model(model_uri)

# Fazer predição
import pandas as pd
novo_cliente = pd.DataFrame([{
    'faixa_idade': 'ENTRE 25 E 29 ANOS',
    'genero': 'MASCULINO',
    'municipio': 'SAO PAULO',
    'regiao': 'SUDESTE',
    'uf': 'SP'
}])

predicao = model.predict(novo_cliente)
probabilidade = model.predict_proba(novo_cliente)

print(f"Risco: {'RISCO GRAVE' if predicao[0] == 1 else 'RISCO BAIXO'}")
print(f"Probabilidade Risco Grave: {probabilidade[0][1]*100:.2f}%")

============================================================================
MÉTODO 2: Carregar Versão Específica do Modelo
============================================================================

import mlflow

# Carregar versão específica
model_version = 2  # Escolha a versão desejada
model_uri = f"models:/ModeloRiscoSeguro/{model_version}"
model = mlflow.sklearn.load_model(model_uri)

# Fazer predição
novo_cliente = pd.DataFrame([{
    'faixa_idade': 'ENTRE 25 E 29 ANOS',
    'genero': 'MASCULINO',
    'municipio': 'SAO PAULO',
    'regiao': 'SUDESTE',
    'uf': 'SP'
}])

predicao = model.predict(novo_cliente)
probabilidade = model.predict_proba(novo_cliente)

print(f"Risco: {'RISCO GRAVE' if predicao[0] == 1 else 'RISCO BAIXO'}")
print(f"Probabilidade: {probabilidade[0][1]*100:.2f}%")

============================================================================
MÉTODO 3: Criar Endpoint MLflow para API REST
============================================================================

# No Databricks, vá para:
# 1. Machine Learning > Models
# 2. Selecione "ModeloRiscoSeguro"
# 3. Clique em "Use model for inference"
# 4. Escolha "Enable Serving"
# 5. Configure o endpoint e deploy

# Depois, chame via API:
import requests
import os

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")

headers = {"Authorization": f"Bearer {token}"}
endpoint = f"https://{host}/model/ModeloRiscoSeguro/1/invocations"

data = {
    "dataframe_records": [{
        'faixa_idade': 'ENTRE 25 E 29 ANOS',
        'genero': 'MASCULINO',
        'municipio': 'SAO PAULO',
        'regiao': 'SUDESTE',
        'uf': 'SP'
    }]
}

response = requests.post(endpoint, headers=headers, json=data)
print(response.json())
""")

# COMMAND ----------
