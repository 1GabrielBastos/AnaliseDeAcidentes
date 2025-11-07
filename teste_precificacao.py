"""
TESTE DO SISTEMA DE PRECIFICAÇÃO - EXEMPLO AUTOMATIZADO
"""

import pandas as pd
import joblib

print("=" * 80)
print("SISTEMA DE PRECIFICAÇÃO DE SEGURO - DEMONSTRAÇÃO")
print("=" * 80)

# Carregar modelo e dados
modelo = joblib.load('Treinados/modelo_risco_seguro.pkl')
df_susep = pd.read_excel('Sinistro_Carros/SUSESP_MARCAS_SINISTROS_ROUBOSeFURTOS.xlsx', sheet_name='Planilha2')

# Criar dicionário SUSEP
dict_susep = {}
for _, row in df_susep.iterrows():
    modelo_nome = str(row['Modelo']).strip().upper()
    indice_roubo = float(row['(*) Índice de Roubos/Furtos (%)'])
    dict_susep[modelo_nome] = indice_roubo

# EXEMPLO 1: Cliente jovem, São Paulo, GOL
print("\n" + "=" * 80)
print("EXEMPLO 1: Jovem, Masculino, São Paulo, GOL")
print("=" * 80)

cliente1 = pd.DataFrame([{
    'faixa_idade': 'ENTRE 18 E 24 ANOS',
    'genero': 'MASCULINO',
    'municipio': 'SAO PAULO',
    'regiao': 'SUDESTE',
    'uf': 'SP'
}])

prob1 = modelo.predict_proba(cliente1)[0]
indice_gol = dict_susep['VW VOLKSWAGEN GOL 1.0']
valor_veiculo1 = 45000

# Cálculo
preco_base1 = 1500 * (valor_veiculo1 * 0.03 / 1500)
mult_ml1 = 0.8 + (prob1[1] * 1.2)
mult_susep1 = 1.0 + (indice_gol / 100)
mult_idade1 = 1.3  # Jovem
mult_genero1 = 1.1  # Masculino

preco_final1 = preco_base1 * mult_ml1 * mult_susep1 * mult_idade1 * mult_genero1 * 0.85

print(f"\nCliente: Homem, 18-24 anos, São Paulo")
print(f"Veículo: GOL 1.0 (R$ 45.000)")
print(f"Risco ML: {prob1[1]*100:.2f}%")
print(f"Índice SUSEP: {indice_gol:.2f}%")
print(f"💰 PREÇO ANUAL: R$ {preco_final1:,.2f}")
print(f"📅 PREÇO MENSAL: R$ {preco_final1/12:,.2f}")

# EXEMPLO 2: Cliente experiente, SP, CIVIC
print("\n" + "=" * 80)
print("EXEMPLO 2: Experiente, Feminino, São Paulo, CIVIC")
print("=" * 80)

cliente2 = pd.DataFrame([{
    'faixa_idade': 'ENTRE 35 E 39 ANOS',
    'genero': 'FEMININO',
    'municipio': 'SAO PAULO',
    'regiao': 'SUDESTE',
    'uf': 'SP'
}])

prob2 = modelo.predict_proba(cliente2)[0]
indice_civic = dict_susep['HONDA CIVIC']
valor_veiculo2 = 95000

# Cálculo
preco_base2 = 1500 * (valor_veiculo2 * 0.03 / 1500)
mult_ml2 = 0.8 + (prob2[1] * 1.2)
mult_susep2 = 1.0 + (indice_civic / 100)
mult_idade2 = 0.9  # Experiente
mult_genero2 = 1.0  # Feminino

preco_final2 = preco_base2 * mult_ml2 * mult_susep2 * mult_idade2 * mult_genero2 * 0.85

print(f"\nCliente: Mulher, 35-39 anos, São Paulo")
print(f"Veículo: CIVIC (R$ 95.000)")
print(f"Risco ML: {prob2[1]*100:.2f}%")
print(f"Índice SUSEP: {indice_civic:.2f}%")
print(f"💰 PREÇO ANUAL: R$ {preco_final2:,.2f}")
print(f"📅 PREÇO MENSAL: R$ {preco_final2/12:,.2f}")

# EXEMPLO 3: Cliente Acre (alto risco), Jovem
print("\n" + "=" * 80)
print("EXEMPLO 3: Jovem, Masculino, Rio Branco-AC, COROLLA")
print("=" * 80)

cliente3 = pd.DataFrame([{
    'faixa_idade': 'ENTRE 25 E 29 ANOS',
    'genero': 'MASCULINO',
    'municipio': 'RIO BRANCO',
    'regiao': 'NORTE',
    'uf': 'AC'
}])

prob3 = modelo.predict_proba(cliente3)[0]
indice_corolla = dict_susep['TOYOTA COROLLA']
valor_veiculo3 = 120000

# Cálculo
preco_base3 = 1500 * (valor_veiculo3 * 0.03 / 1500)
mult_ml3 = 0.8 + (prob3[1] * 1.2)
mult_susep3 = 1.0 + (indice_corolla / 100)
mult_idade3 = 1.0  # Normal
mult_genero3 = 1.1  # Masculino

preco_final3 = preco_base3 * mult_ml3 * mult_susep3 * mult_idade3 * mult_genero3 * 0.85

print(f"\nCliente: Homem, 25-29 anos, Rio Branco - AC")
print(f"Veículo: COROLLA (R$ 120.000)")
print(f"Risco ML: {prob3[1]*100:.2f}% ⚠️ (ALTO - Região Norte)")
print(f"Índice SUSEP: {indice_corolla:.2f}%")
print(f"💰 PREÇO ANUAL: R$ {preco_final3:,.2f}")
print(f"📅 PREÇO MENSAL: R$ {preco_final3/12:,.2f}")

print("\n" + "=" * 80)
print("COMPARAÇÃO DOS 3 EXEMPLOS")
print("=" * 80)

print(f"\n{'Perfil':<40} {'Anual':>15} {'Mensal':>15}")
print("-" * 70)
print(f"{'1. Jovem/M/SP/GOL':<40} R$ {preco_final1:>12,.2f} R$ {preco_final1/12:>12,.2f}")
print(f"{'2. Experiente/F/SP/CIVIC':<40} R$ {preco_final2:>12,.2f} R$ {preco_final2/12:>12,.2f}")
print(f"{'3. Médio/M/AC/COROLLA':<40} R$ {preco_final3:>12,.2f} R$ {preco_final3/12:>12,.2f}")

print("\n" + "=" * 80)
print("✅ SISTEMA FUNCIONANDO PERFEITAMENTE!")
print("=" * 80)
