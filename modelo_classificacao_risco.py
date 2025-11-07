"""
Sistema de Classificação de Risco para Precificação de Seguros
Modelo de Machine Learning para prever risco grave de acidentes

Autor: Sistema de Precificação de Seguros
Data: Novembro 2025
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve,
    precision_recall_curve,
    f1_score
)
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. CARREGAR O DATASET
# ==============================================================================
print("=" * 80)
print("ETAPA 1: Carregando o Dataset")
print("=" * 80)

# Carregar os dados dos 3 meses (202508, 202509, 202510)
meses = ['202508', '202509', '202510']
dataframes = []

for mes in meses:
    caminho = f'Tratados/{mes}/Vitimas_DadosAbertos_{mes}12.csv'
    print(f"\n📂 Carregando {caminho}...")
    try:
        df_temp = pd.read_csv(caminho, sep=';', encoding='utf-8')
        dataframes.append(df_temp)
        print(f"   ✓ {len(df_temp):,} registros carregados")
    except Exception as e:
        print(f"   ⚠️  Erro ao carregar {caminho}: {e}")

# Unificar todos os dataframes
df = pd.concat(dataframes, ignore_index=True)

print(f"\n{'='*80}")
print(f"✓ Dataset unificado criado com sucesso!")
print(f"  - Total de registros: {len(df):,}")
print(f"  - Total de colunas: {len(df.columns)}")
print(f"\nColunas disponíveis:")
for col in df.columns:
    print(f"  - {col}")
print(f"\nPrimeiras linhas do dataset:")
print(df.head())
print(f"\nInformações do dataset:")
print(df.info())

# ==============================================================================
# 2. CRIAR A VARIÁVEL ALVO (TARGET): risco_grave
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 2: Criando a Variável Alvo 'risco_grave'")
print("=" * 80)

# Criar coluna binária: 1 se houver óbito, 0 caso contrário
# Nota: Como não temos gravidade_lesao neste dataset, usaremos apenas qtde_obitos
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

# ==============================================================================
# 3. PREPARAR FEATURES (X) E TARGET (y)
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 3: Preparando Features e Target")
print("=" * 80)

# Definir as features que vamos usar
# Baseado nas colunas disponíveis no arquivo Vitimas_DadosAbertos
features_categoricas_ordinais = ['faixa_idade']  # Ex: 'ENTRE 25 E 29 ANOS'
features_categoricas_nominais = ['genero', 'municipio', 'regiao', 'uf']  # Ex: 'MASCULINO', 'FEMININO'
features_numericas = []  # Não temos features numéricas neste dataset

# Verificar quais colunas existem no dataset
colunas_disponiveis = df.columns.tolist()
print(f"\nColunas disponíveis no dataset:")
for col in colunas_disponiveis:
    print(f"  - {col}")

# Ajustar features baseado no que está disponível
features_para_usar = []

# Adicionar categóricas ordinais se existirem
for feat in features_categoricas_ordinais:
    if feat in colunas_disponiveis:
        features_para_usar.append(feat)
    else:
        print(f"\n⚠️  Coluna '{feat}' não encontrada. Removendo das features.")
        features_categoricas_ordinais.remove(feat)

# Adicionar categóricas nominais se existirem
for feat in features_categoricas_nominais:
    if feat in colunas_disponiveis:
        features_para_usar.append(feat)
    else:
        print(f"\n⚠️  Coluna '{feat}' não encontrada. Removendo das features.")
        features_categoricas_nominais.remove(feat)

# Adicionar numéricas se existirem
features_numericas_disponiveis = []
for feat in features_numericas:
    if feat in colunas_disponiveis:
        features_para_usar.append(feat)
        features_numericas_disponiveis.append(feat)
    else:
        print(f"\n⚠️  Coluna '{feat}' não encontrada. Removendo das features.")

# Remover linhas com valores faltantes nas features ou no target
df_clean = df[features_para_usar + ['risco_grave']].dropna()

print(f"\n✓ Features selecionadas: {features_para_usar}")
print(f"✓ Registros após remover valores faltantes: {len(df_clean):,}")

# Separar X e y
X = df_clean[features_para_usar]
y = df_clean['risco_grave']

print(f"\n✓ Shape de X (features): {X.shape}")
print(f"✓ Shape de y (target): {y.shape}")

# ==============================================================================
# 4. CRIAR O PIPELINE DE PRÉ-PROCESSAMENTO
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 4: Criando Pipeline de Pré-processamento")
print("=" * 80)

# Lista de transformadores para o ColumnTransformer
transformers = []

# Transformer para features ordinais (faixa_idade)
if features_categoricas_ordinais:
    # Definir ordem para faixa_idade (ajuste conforme seus dados)
    # Exemplo: ['0-17', '18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    categorias_idade = [
        sorted(df[col].dropna().unique().tolist()) 
        for col in features_categoricas_ordinais
    ]
    
    ordinal_transformer = Pipeline(steps=[
        ('ordinal', OrdinalEncoder(categories=categorias_idade, handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    transformers.append(('ord', ordinal_transformer, features_categoricas_ordinais))
    print(f"✓ OrdinalEncoder configurado para: {features_categoricas_ordinais}")

# Transformer para features nominais (genero, municipio)
if features_categoricas_nominais:
    nominal_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    transformers.append(('nom', nominal_transformer, features_categoricas_nominais))
    print(f"✓ OneHotEncoder configurado para: {features_categoricas_nominais}")

# Transformer para features numéricas (frota_circulante, populacao)
if features_numericas_disponiveis:
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    transformers.append(('num', numeric_transformer, features_numericas_disponiveis))
    print(f"✓ StandardScaler configurado para: {features_numericas_disponiveis}")

# Criar o ColumnTransformer
preprocessor = ColumnTransformer(transformers=transformers)

print("\n✓ Pipeline de pré-processamento criado com sucesso!")

# ==============================================================================
# 5. DIVIDIR EM TREINO E TESTE
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 5: Dividindo dados em Treino e Teste")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% para teste
    random_state=42,    # Reprodutibilidade
    stratify=y          # Manter proporção das classes
)

print(f"✓ Divisão realizada!")
print(f"  - Treino: {len(X_train):,} registros ({len(X_train)/len(X)*100:.1f}%)")
print(f"  - Teste:  {len(X_test):,} registros ({len(X_test)/len(X)*100:.1f}%)")
print(f"\nDistribuição no conjunto de treino:")
print(y_train.value_counts())
print(f"\nDistribuição no conjunto de teste:")
print(y_test.value_counts())

# ==============================================================================
# 6. CRIAR E TREINAR O MODELO
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 6: Criando e Treinando o Modelo")
print("=" * 80)

# Criar pipeline completo: pré-processamento + modelo
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,           # Número de árvores
        max_depth=10,                # Profundidade máxima
        min_samples_split=50,        # Mínimo de amostras para dividir
        min_samples_leaf=20,         # Mínimo de amostras em folha
        class_weight='balanced',     # CRUCIAL para dados desbalanceados!
        random_state=42,
        n_jobs=-1,                   # Usar todos os cores disponíveis
        verbose=1                    # Mostrar progresso
    ))
])

print("✓ Pipeline completo criado!")
print("\nIniciando treinamento...")
print("-" * 80)

# Treinar o modelo
model_pipeline.fit(X_train, y_train)

print("-" * 80)
print("✓ Modelo treinado com sucesso!")

# ==============================================================================
# 7. AVALIAR O MODELO
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 7: Avaliando o Modelo")
print("=" * 80)

# Fazer predições
y_pred = model_pipeline.predict(X_test)
y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]  # Probabilidade classe 1

# Acurácia (pode ser enganosa em dados desbalanceados!)
accuracy = model_pipeline.score(X_test, y_test)
print(f"\nAcurácia: {accuracy:.4f}")
print("⚠️  Nota: Acurácia pode ser enganosa em dados desbalanceados!\n")

# Classification Report (métricas por classe)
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

# ROC AUC Score (melhor métrica para dados desbalanceados)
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

# F1-Score (importante para dados desbalanceados)
f1 = f1_score(y_test, y_pred)
print(f"\n✓ F1-Score (classe positiva): {f1:.4f}")

# Importância das Features (se disponível)
print("\n" + "=" * 80)
print("IMPORTÂNCIA DAS FEATURES")
print("=" * 80)

try:
    # Obter nomes das features após transformação
    feature_names = []
    
    # Features ordinais mantêm o nome
    if features_categoricas_ordinais:
        feature_names.extend(features_categoricas_ordinais)
    
    # Features one-hot encoded têm novos nomes
    if features_categoricas_nominais:
        onehot_encoder = preprocessor.named_transformers_['nom'].named_steps['onehot']
        onehot_features = onehot_encoder.get_feature_names_out(features_categoricas_nominais)
        feature_names.extend(onehot_features)
    
    # Features numéricas mantêm o nome
    if features_numericas_disponiveis:
        feature_names.extend(features_numericas_disponiveis)
    
    # Obter importâncias
    importances = model_pipeline.named_steps['classifier'].feature_importances_
    
    # Criar DataFrame de importâncias
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Features mais importantes:")
    print(feature_importance_df.head(10).to_string(index=False))
    
except Exception as e:
    print(f"⚠️  Não foi possível extrair importância das features: {e}")

# ==============================================================================
# 8. EXEMPLO DE USO DO MODELO (PREDIÇÃO)
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 8: Exemplo de Uso do Modelo")
print("=" * 80)

print("\n✓ Como usar o modelo para prever o risco de um novo cliente:\n")

# Criar exemplo de novo cliente com dados reais do dataset
exemplo_dados = {
    'faixa_idade': 'ENTRE 25 E 29 ANOS',
    'genero': 'MASCULINO',
    'municipio': 'SAO PAULO',
    'regiao': 'SUDESTE',
    'uf': 'SP'
}

# Criar DataFrame com as features na ordem correta
exemplo_cliente = pd.DataFrame([exemplo_dados])[features_para_usar]

print("Dados do cliente:")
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

# ==============================================================================
# 9. SALVAR O MODELO
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 9: Salvando o Modelo")
print("=" * 80)

import joblib
import os

# Criar pasta Treinados se não existir
os.makedirs('Treinados', exist_ok=True)

# Salvar o modelo completo (pipeline)
joblib.dump(model_pipeline, 'Treinados/modelo_risco_seguro.pkl')
print("✓ Modelo salvo como 'Treinados/modelo_risco_seguro.pkl'")

# Salvar informações adicionais
metadata = {
    'features': features_para_usar,
    'roc_auc_score': roc_auc,
    'f1_score': f1,
    'accuracy': accuracy,
    'classes': ['Risco Baixo', 'Risco Grave']
}
joblib.dump(metadata, 'Treinados/modelo_metadata.pkl')
print("✓ Metadata salvo como 'Treinados/modelo_metadata.pkl'")

print("\n" + "=" * 80)
print("PROCESSO COMPLETO! 🎉")
print("=" * 80)
print("\nArquivos salvos na pasta 'Treinados/':")
print("  - modelo_risco_seguro.pkl (modelo treinado)")
print("  - modelo_metadata.pkl (informações do modelo)")
print("\nPróximos passos:")
print("1. Avaliar se o ROC AUC Score está satisfatório (idealmente > 0.8)")
print("2. Se necessário, ajustar hiperparâmetros do RandomForest")
print("3. Considerar outros algoritmos (XGBoost, LightGBM) se performance não for boa")
print("4. Integrar o modelo ao sistema de precificação (frontend)")
print("\nPara carregar o modelo no frontend:")
print("  import joblib")
print("  model = joblib.load('Treinados/modelo_risco_seguro.pkl')")
print("  metadata = joblib.load('Treinados/modelo_metadata.pkl')")
print("  predicao = model.predict(novo_cliente_df)")
print("  probabilidade = model.predict_proba(novo_cliente_df)")
print("=" * 80)
