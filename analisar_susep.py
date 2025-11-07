"""
Script para analisar os dados SUSEP de Sinistros, Roubos e Furtos
"""

import pandas as pd

print("=" * 80)
print("ANÁLISE DOS DADOS SUSEP - MARCAS, SINISTROS, ROUBOS E FURTOS")
print("=" * 80)

# Carregar o arquivo Excel
caminho = 'Sinistro_Carros/SUSESP_MARCAS_SINISTROS_ROUBOSeFURTOS.xlsx'
print(f"\n📂 Carregando arquivo: {caminho}")

# Ler o Excel (pode ter múltiplas abas)
excel_file = pd.ExcelFile(caminho)

print(f"\n✓ Arquivo carregado com sucesso!")
print(f"\n📋 Abas disponíveis no arquivo Excel:")
for i, sheet in enumerate(excel_file.sheet_names, 1):
    print(f"   {i}. {sheet}")

print("\n" + "=" * 80)
print("ANÁLISE DETALHADA DE CADA ABA")
print("=" * 80)

# Analisar cada aba
for sheet_name in excel_file.sheet_names:
    print(f"\n{'='*80}")
    print(f"ABA: {sheet_name}")
    print(f"{'='*80}")
    
    # Carregar a aba
    df = pd.read_excel(caminho, sheet_name=sheet_name)
    
    print(f"\n📊 Informações Gerais:")
    print(f"   - Total de linhas: {len(df):,}")
    print(f"   - Total de colunas: {len(df.columns)}")
    
    print(f"\n📋 Colunas disponíveis:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i}. {col}")
    
    print(f"\n📄 Primeiras 10 linhas:")
    print(df.head(10).to_string())
    
    print(f"\n📈 Estatísticas descritivas (colunas numéricas):")
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    if len(numeric_cols) > 0:
        print(df[numeric_cols].describe().to_string())
    else:
        print("   Sem colunas numéricas")
    
    print(f"\n🔍 Valores únicos nas primeiras colunas categóricas:")
    categorical_cols = df.select_dtypes(include=['object']).columns[:3]
    for col in categorical_cols:
        unique_count = df[col].nunique()
        print(f"\n   {col}: {unique_count} valores únicos")
        if unique_count <= 20:
            print(f"   Valores: {df[col].unique().tolist()}")
        else:
            print(f"   Primeiros 10: {df[col].unique()[:10].tolist()}")
    
    print("\n" + "-" * 80)

print("\n" + "=" * 80)
print("💡 RESUMO E RECOMENDAÇÕES")
print("=" * 80)

print("""
✓ DADOS DISPONÍVEIS NO ARQUIVO SUSEP:

Este arquivo contém informações sobre sinistros, roubos e furtos por marca/modelo
de veículo, que podem ser usados como MULTIPLICADOR DE RISCO no cálculo do seguro.

🎯 COMO USAR NO SISTEMA DE PRECIFICAÇÃO:

1. Extrair o índice de sinistralidade por marca/modelo
2. Usar como multiplicador no preço base do seguro
3. Exemplo: 
   - Marca com alto índice de roubo = preço * 1.5
   - Marca com baixo índice de roubo = preço * 0.8

📊 PRÓXIMOS PASSOS:

1. Identificar qual coluna representa o índice de sinistralidade
2. Criar um dicionário: {marca_modelo: multiplicador_risco}
3. Integrar com o modelo de ML já treinado
4. Calcular preço final = preço_base * prob_risco * mult_marca

""")

print("=" * 80)
print("ANÁLISE COMPLETA! ✅")
print("=" * 80)
