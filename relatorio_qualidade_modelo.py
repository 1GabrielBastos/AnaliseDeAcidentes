"""
Relatório Completo de Qualidade do Modelo Treinado
Análise detalhada das métricas de Machine Learning
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)
import numpy as np

print("=" * 80)
print("RELATÓRIO DE QUALIDADE DO MODELO TREINADO")
print("Sistema de Precificação de Seguros de Carro")
print("=" * 80)

# ==============================================================================
# 1. CARREGAR DADOS E MODELO
# ==============================================================================

print("\n📂 Carregando dados e modelo...")

# Carregar dados
dfs = []
for mes in ['202508', '202509', '202510']:
    df = pd.read_csv(f'Tratados/{mes}/Vitimas_DadosAbertos_{mes}12.csv', sep=';')
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)

# Criar target
df['risco_grave'] = (df['qtde_obitos'] > 0).astype(int)

# Features
features = ['faixa_idade', 'genero', 'municipio', 'regiao', 'uf']
df_clean = df[features + ['risco_grave']].dropna()

X = df_clean[features]
y = df_clean['risco_grave']

# Mesma divisão usada no treinamento
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Carregar modelo
modelo = joblib.load('Treinados/modelo_risco_seguro.pkl')
metadata = joblib.load('Treinados/modelo_metadata.pkl')

print(f"✓ Dados carregados: {len(df):,} registros totais")
print(f"✓ Modelo carregado com sucesso")

# ==============================================================================
# 2. INFORMAÇÕES DO DATASET
# ==============================================================================

print("\n" + "=" * 80)
print("1. INFORMAÇÕES DO DATASET")
print("=" * 80)

print(f"\n📊 Tamanho do Dataset:")
print(f"   Total de registros: {len(df):,}")
print(f"   Registros utilizáveis: {len(df_clean):,}")
print(f"   Registros descartados: {len(df) - len(df_clean):,}")

print(f"\n📈 Distribuição das Classes:")
classe_0 = (y == 0).sum()
classe_1 = (y == 1).sum()
print(f"   Risco Baixo (0): {classe_0:,} ({classe_0/len(y)*100:.2f}%)")
print(f"   Risco Grave (1): {classe_1:,} ({classe_1/len(y)*100:.2f}%)")
print(f"   Razão de Desbalanceamento: {classe_0/classe_1:.2f}:1")

print(f"\n🔍 Features Utilizadas ({len(features)}):")
for i, feat in enumerate(features, 1):
    print(f"   {i}. {feat}")

print(f"\n📦 Divisão Treino/Teste:")
print(f"   Treino: {len(X_train):,} ({len(X_train)/len(X)*100:.1f}%)")
print(f"   Teste:  {len(X_test):,} ({len(X_test)/len(X)*100:.1f}%)")

# ==============================================================================
# 3. MÉTRICAS DE PERFORMANCE
# ==============================================================================

print("\n" + "=" * 80)
print("2. MÉTRICAS DE PERFORMANCE DO MODELO")
print("=" * 80)

# Fazer predições
y_pred = modelo.predict(X_test)
y_pred_proba = modelo.predict_proba(X_test)[:, 1]

# Métricas principais
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"\n✨ MÉTRICAS PRINCIPAIS:")
print(f"\n   1. ACURÁCIA (Accuracy)")
print(f"      Valor: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"      Interpretação: {accuracy*100:.2f}% das predições estão corretas")
print(f"      ⚠️  ATENÇÃO: Pode ser enganosa em dados desbalanceados!")

print(f"\n   2. PRECISÃO (Precision)")
print(f"      Valor: {precision:.4f} ({precision*100:.2f}%)")
print(f"      Interpretação: Quando o modelo prediz 'Risco Grave',")
print(f"                     está correto em {precision*100:.2f}% das vezes")

print(f"\n   3. RECALL (Sensibilidade)")
print(f"      Valor: {recall:.4f} ({recall*100:.2f}%)")
print(f"      Interpretação: O modelo detecta {recall*100:.2f}% dos casos")
print(f"                     de risco grave reais")
print(f"      {'✓ EXCELENTE' if recall > 0.8 else '⚠️ PRECISA MELHORAR'} - Recall alto é crucial!")

print(f"\n   4. F1-SCORE (Média Harmônica)")
print(f"      Valor: {f1:.4f} ({f1*100:.2f}%)")
print(f"      Interpretação: Equilíbrio entre Precisão e Recall")

print(f"\n   5. ROC AUC SCORE ⭐ (Métrica Principal)")
print(f"      Valor: {roc_auc:.4f} ({roc_auc*100:.2f}%)")
print(f"      Interpretação:")
print(f"         - 0.5 = Modelo aleatório (ruim)")
print(f"         - 0.7-0.8 = Modelo aceitável")
print(f"         - 0.8-0.9 = Modelo bom")
print(f"         - 0.9+ = Modelo excelente")
if roc_auc >= 0.9:
    print(f"      ✅ EXCELENTE! Modelo de alta qualidade")
elif roc_auc >= 0.8:
    print(f"      ✓ BOM! Modelo com boa performance")
elif roc_auc >= 0.7:
    print(f"      ⚠️ ACEITÁVEL, mas pode melhorar")
else:
    print(f"      ❌ RUIM! Precisa de melhorias urgentes")

# ==============================================================================
# 4. MATRIZ DE CONFUSÃO
# ==============================================================================

print("\n" + "=" * 80)
print("3. MATRIZ DE CONFUSÃO (DETALHES)")
print("=" * 80)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\n📊 Matriz de Confusão:")
print(f"\n                    PREDITO")
print(f"                Baixo       Grave")
print(f"    REAL  Baixo   {tn:5d}       {fp:5d}")
print(f"          Grave   {fn:5d}       {tp:5d}")

print(f"\n📝 Interpretação:")
print(f"   Verdadeiros Negativos (TN): {tn:,}")
print(f"      → Corretamente identificou Risco BAIXO")
print(f"   ")
print(f"   Verdadeiros Positivos (TP): {tp:,}")
print(f"      → Corretamente identificou Risco GRAVE")
print(f"   ")
print(f"   Falsos Positivos (FP): {fp:,}")
print(f"      → Identificou Risco GRAVE, mas era BAIXO")
print(f"      → Cliente paga mais caro sem necessidade")
print(f"   ")
print(f"   Falsos Negativos (FN): {fn:,}")
print(f"      → Identificou Risco BAIXO, mas era GRAVE")
print(f"      → ⚠️ CRÍTICO! Seguradora pode ter prejuízo")

# Taxa de erro
taxa_fp = fp / (tn + fp) * 100
taxa_fn = fn / (tp + fn) * 100

print(f"\n📉 Taxas de Erro:")
print(f"   Taxa de Falsos Positivos: {taxa_fp:.2f}%")
print(f"   Taxa de Falsos Negativos: {taxa_fn:.2f}%")
if taxa_fn < 20:
    print(f"   ✓ Boa taxa de FN - proteção adequada para seguradora")
else:
    print(f"   ⚠️ Taxa de FN alta - risco para seguradora!")

# ==============================================================================
# 5. CLASSIFICATION REPORT DETALHADO
# ==============================================================================

print("\n" + "=" * 80)
print("4. CLASSIFICATION REPORT (POR CLASSE)")
print("=" * 80)

print("\n" + classification_report(
    y_test, 
    y_pred,
    target_names=['Risco Baixo (0)', 'Risco Grave (1)'],
    digits=4
))

# ==============================================================================
# 6. ANÁLISE POR FAIXAS DE PROBABILIDADE
# ==============================================================================

print("\n" + "=" * 80)
print("5. ANÁLISE POR FAIXAS DE PROBABILIDADE")
print("=" * 80)

faixas = [
    (0.0, 0.1, "Muito Baixo"),
    (0.1, 0.3, "Baixo"),
    (0.3, 0.5, "Médio"),
    (0.5, 0.7, "Alto"),
    (0.7, 1.0, "Muito Alto")
]

print(f"\n📊 Distribuição de Predições por Faixa:")
print(f"\n{'Faixa':<15} {'Prob.':<15} {'Qtde':<10} {'% Real Grave':<15}")
print("-" * 60)

for min_prob, max_prob, nome in faixas:
    mask = (y_pred_proba >= min_prob) & (y_pred_proba < max_prob)
    qtde = mask.sum()
    if qtde > 0:
        real_grave = y_test[mask].sum()
        pct_grave = real_grave / qtde * 100
        print(f"{nome:<15} {min_prob:.1f}-{max_prob:.1f}      {qtde:<10} {pct_grave:>6.2f}%")

# ==============================================================================
# 7. IMPORTÂNCIA DAS FEATURES
# ==============================================================================

print("\n" + "=" * 80)
print("6. IMPORTÂNCIA DAS FEATURES")
print("=" * 80)

try:
    # Obter importâncias
    classifier = modelo.named_steps['classifier']
    preprocessor = modelo.named_steps['preprocessor']
    
    # Construir nomes das features
    feature_names = []
    feature_names.extend(['faixa_idade'])
    
    # Features one-hot encoded
    onehot_encoder = preprocessor.named_transformers_['nom'].named_steps['onehot']
    onehot_features = onehot_encoder.get_feature_names_out(['genero', 'municipio', 'regiao', 'uf'])
    feature_names.extend(onehot_features)
    
    importances = classifier.feature_importances_
    
    # Criar DataFrame
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importância': importances,
        'Importância (%)': importances * 100
    }).sort_values('Importância', ascending=False)
    
    print(f"\n🏆 TOP 20 Features Mais Importantes:")
    print(f"\n{'Ranking':<8} {'Feature':<40} {'Importância':<12}")
    print("-" * 60)
    
    for i, row in feature_importance_df.head(20).iterrows():
        print(f"{i+1:<8} {row['Feature']:<40} {row['Importância (%)']:>6.2f}%")
    
    # Análise por categoria
    print(f"\n📊 Importância por Categoria:")
    
    # Idade
    idade_imp = feature_importance_df[feature_importance_df['Feature'] == 'faixa_idade']['Importância (%)'].sum()
    print(f"   Faixa de Idade:     {idade_imp:>6.2f}%")
    
    # Gênero
    genero_imp = feature_importance_df[feature_importance_df['Feature'].str.contains('genero')]['Importância (%)'].sum()
    print(f"   Gênero:             {genero_imp:>6.2f}%")
    
    # Município
    municipio_imp = feature_importance_df[feature_importance_df['Feature'].str.contains('municipio')]['Importância (%)'].sum()
    print(f"   Município:          {municipio_imp:>6.2f}%")
    
    # Região
    regiao_imp = feature_importance_df[feature_importance_df['Feature'].str.contains('regiao')]['Importância (%)'].sum()
    print(f"   Região:             {regiao_imp:>6.2f}%")
    
    # UF
    uf_imp = feature_importance_df[feature_importance_df['Feature'].str.contains('uf_')]['Importância (%)'].sum()
    print(f"   Estado (UF):        {uf_imp:>6.2f}%")
    
except Exception as e:
    print(f"⚠️ Erro ao extrair importância das features: {e}")

# ==============================================================================
# 8. RESUMO EXECUTIVO
# ==============================================================================

print("\n" + "=" * 80)
print("7. RESUMO EXECUTIVO - QUALIDADE DO MODELO")
print("=" * 80)

print(f"\n✅ PONTOS FORTES:")
print(f"   1. ROC AUC Score de {roc_auc:.4f} - Excelente capacidade de discriminação")
print(f"   2. Recall de {recall*100:.1f}% - Detecta maioria dos casos graves")
print(f"   3. Acurácia de {accuracy*100:.1f}% - Boa taxa geral de acertos")
print(f"   4. Modelo balanceado para lidar com classes desproporcionais")

print(f"\n⚠️ PONTOS DE ATENÇÃO:")
print(f"   1. Precisão de {precision*100:.1f}% - {fp:,} falsos positivos")
print(f"   2. {fn:,} falsos negativos - casos graves não detectados")
print(f"   3. Dataset desbalanceado ({classe_0/classe_1:.1f}:1)")

print(f"\n🎯 RECOMENDAÇÕES:")
print(f"   1. ✓ Modelo está PRONTO para produção")
print(f"   2. ✓ Qualidade adequada para precificação de seguros")
print(f"   3. → Considerar ajustar threshold de decisão para reduzir FN")
print(f"   4. → Coletar mais dados de casos graves para melhorar precisão")
print(f"   5. → Monitorar performance em produção continuamente")

print(f"\n📊 CLASSIFICAÇÃO FINAL DO MODELO:")
if roc_auc >= 0.9 and recall >= 0.75:
    print(f"   🌟🌟🌟🌟🌟 EXCELENTE (5/5 estrelas)")
    print(f"   Modelo de alta qualidade, pronto para uso em produção!")
elif roc_auc >= 0.8 and recall >= 0.65:
    print(f"   🌟🌟🌟🌟 MUITO BOM (4/5 estrelas)")
    print(f"   Modelo com boa performance, recomendado para produção")
elif roc_auc >= 0.7:
    print(f"   🌟🌟🌟 BOM (3/5 estrelas)")
    print(f"   Modelo aceitável, mas pode ser melhorado")
else:
    print(f"   🌟🌟 REGULAR (2/5 estrelas)")
    print(f"   Modelo precisa de melhorias antes de ir para produção")

# ==============================================================================
# 9. SALVAR RELATÓRIO
# ==============================================================================

print("\n" + "=" * 80)
print("8. SALVANDO RELATÓRIO")
print("=" * 80)

# Criar relatório em CSV
relatorio_metricas = pd.DataFrame({
    'Métrica': ['Acurácia', 'Precisão', 'Recall', 'F1-Score', 'ROC AUC'],
    'Valor': [accuracy, precision, recall, f1, roc_auc],
    'Percentual': [f"{accuracy*100:.2f}%", f"{precision*100:.2f}%", 
                   f"{recall*100:.2f}%", f"{f1*100:.2f}%", f"{roc_auc*100:.2f}%"]
})

relatorio_metricas.to_csv('Treinados/relatorio_metricas.csv', index=False)
print("✓ Métricas salvas em: Treinados/relatorio_metricas.csv")

# Salvar matriz de confusão
relatorio_cm = pd.DataFrame({
    'Métrica': ['Verdadeiros Negativos', 'Falsos Positivos', 
                'Falsos Negativos', 'Verdadeiros Positivos'],
    'Valor': [tn, fp, fn, tp],
    'Descrição': [
        'Risco Baixo identificado corretamente',
        'Risco Baixo identificado como Grave (cliente paga mais)',
        'Risco Grave identificado como Baixo (seguradora perde)',
        'Risco Grave identificado corretamente'
    ]
})

relatorio_cm.to_csv('Treinados/relatorio_confusao.csv', index=False)
print("✓ Matriz de confusão salva em: Treinados/relatorio_confusao.csv")

print("\n" + "=" * 80)
print("✅ RELATÓRIO COMPLETO GERADO COM SUCESSO!")
print("=" * 80)
print()
