"""
Sistema Completo de Precificação de Seguro de Carro
Integra Modelo de ML (RENAEST) + Dados SUSEP + Lógica de Negócio
"""

import pandas as pd
import joblib
import numpy as np

# ==============================================================================
# CONFIGURAÇÕES DO SISTEMA
# ==============================================================================

# Preço base do seguro (em R$) - você pode ajustar
PRECO_BASE = 1500.00

# Fatores de ajuste adicionais
FATOR_IDADE_JOVEM = 1.3  # Motoristas jovens pagam mais
FATOR_IDADE_EXPERIENTE = 0.9  # Motoristas experientes pagam menos
FATOR_GENERO_MASCULINO = 1.1  # Estatisticamente mais sinistros
FATOR_GENERO_FEMININO = 1.0

# Descontos promocionais
DESCONTO_PROMOCIONAL = 0.85  # 15% de desconto

# ==============================================================================
# 1. CARREGAR MODELO E DADOS
# ==============================================================================

print("=" * 80)
print("SISTEMA DE PRECIFICAÇÃO DE SEGURO DE CARRO")
print("=" * 80)

print("\n📂 Carregando recursos do sistema...")

# Carregar modelo de ML
import os
caminho_modelo = 'Treinados/modelo_risco_seguro.pkl'
if not os.path.exists(caminho_modelo):
    print(f"❌ ERRO: Arquivo {caminho_modelo} não encontrado!")
    print("Execute primeiro o script: modelo_classificacao_risco.py")
    exit(1)

modelo = joblib.load(caminho_modelo)
metadata = joblib.load('Treinados/modelo_metadata.pkl')
print("✓ Modelo de ML carregado")

# Carregar dados SUSEP
df_susep = pd.read_excel('Sinistro_Carros/SUSESP_MARCAS_SINISTROS_ROUBOSeFURTOS.xlsx', 
                          sheet_name='Planilha2')
print("✓ Dados SUSEP carregados")
print(f"   {len(df_susep)} modelos de veículos disponíveis")

# ==============================================================================
# 2. PREPARAR DADOS SUSEP
# ==============================================================================

# Criar dicionário de modelos e índices
dict_susep = {}
for _, row in df_susep.iterrows():
    modelo_nome = str(row['Modelo']).strip().upper()
    indice_roubo = float(row['(*) Índice de Roubos/Furtos (%)'])
    dict_susep[modelo_nome] = indice_roubo

# Lista de modelos para escolha
modelos_disponiveis = sorted(dict_susep.keys())

print("\n" + "=" * 80)
print("COLETA DE INFORMAÇÕES DO CLIENTE")
print("=" * 80)

# ==============================================================================
# 3. COLETAR INFORMAÇÕES DO CLIENTE
# ==============================================================================

print("\n📋 Por favor, forneça as seguintes informações:\n")

# 3.1 Faixa de Idade
print("1️⃣  FAIXA DE IDADE")
print("    1. ENTRE 18 E 24 ANOS")
print("    2. ENTRE 25 E 29 ANOS")
print("    3. ENTRE 30 E 34 ANOS")
print("    4. ENTRE 35 E 39 ANOS")
print("    5. ENTRE 40 E 44 ANOS")
print("    6. ENTRE 45 E 49 ANOS")
print("    7. ENTRE 50 E 54 ANOS")
print("    8. ENTRE 55 E 59 ANOS")
print("    9. ENTRE 60 E 64 ANOS")
print("   10. ACIMA DE 64 ANOS")

opcao_idade = input("\n   Escolha (1-10): ")
mapa_idade = {
    '1': 'ENTRE 18 E 24 ANOS',
    '2': 'ENTRE 25 E 29 ANOS',
    '3': 'ENTRE 30 E 34 ANOS',
    '4': 'ENTRE 35 E 39 ANOS',
    '5': 'ENTRE 40 E 44 ANOS',
    '6': 'ENTRE 45 E 49 ANOS',
    '7': 'ENTRE 50 E 54 ANOS',
    '8': 'ENTRE 55 E 59 ANOS',
    '9': 'ENTRE 60 E 64 ANOS',
    '10': 'ACIMA DE 64 ANOS'
}
faixa_idade = mapa_idade.get(opcao_idade, 'ENTRE 25 E 29 ANOS')

# 3.2 Gênero
print("\n2️⃣  GÊNERO")
print("    1. MASCULINO")
print("    2. FEMININO")
opcao_genero = input("\n   Escolha (1-2): ")
genero = 'MASCULINO' if opcao_genero == '1' else 'FEMININO'

# 3.3 Estado (UF)
print("\n3️⃣  ESTADO (UF)")
print("    1. AC (Acre)")
print("    2. AL (Alagoas)")
print("    3. AM (Amazonas)")
print("    4. BA (Bahia)")
print("    5. CE (Ceará)")
print("    6. DF (Distrito Federal)")
print("    7. ES (Espírito Santo)")
print("    8. GO (Goiás)")
print("    9. MA (Maranhão)")
print("   10. MG (Minas Gerais)")
print("   11. MS (Mato Grosso do Sul)")
print("   12. MT (Mato Grosso)")
print("   13. PA (Pará)")
print("   14. PB (Paraíba)")
print("   15. PE (Pernambuco)")
print("   16. PI (Piauí)")
print("   17. PR (Paraná)")
print("   18. RJ (Rio de Janeiro)")
print("   19. RN (Rio Grande do Norte)")
print("   20. RO (Rondônia)")
print("   21. RR (Roraima)")
print("   22. RS (Rio Grande do Sul)")
print("   23. SC (Santa Catarina)")
print("   24. SE (Sergipe)")
print("   25. SP (São Paulo)")
print("   26. TO (Tocantins)")

opcao_uf = input("\n   Escolha (1-26): ")
mapa_uf = {
    '1': ('AC', 'NORTE'), '2': ('AL', 'NORDESTE'), '3': ('AM', 'NORTE'),
    '4': ('BA', 'NORDESTE'), '5': ('CE', 'NORDESTE'), '6': ('DF', 'CENTRO-OESTE'),
    '7': ('ES', 'SUDESTE'), '8': ('GO', 'CENTRO-OESTE'), '9': ('MA', 'NORDESTE'),
    '10': ('MG', 'SUDESTE'), '11': ('MS', 'CENTRO-OESTE'), '12': ('MT', 'CENTRO-OESTE'),
    '13': ('PA', 'NORTE'), '14': ('PB', 'NORDESTE'), '15': ('PE', 'NORDESTE'),
    '16': ('PI', 'NORDESTE'), '17': ('PR', 'SUL'), '18': ('RJ', 'SUDESTE'),
    '19': ('RN', 'NORDESTE'), '20': ('RO', 'NORTE'), '21': ('RR', 'NORTE'),
    '22': ('RS', 'SUL'), '23': ('SC', 'SUL'), '24': ('SE', 'NORDESTE'),
    '25': ('SP', 'SUDESTE'), '26': ('TO', 'NORTE')
}
uf, regiao = mapa_uf.get(opcao_uf, ('SP', 'SUDESTE'))

# 3.4 Município
print(f"\n4️⃣  MUNICÍPIO (no estado {uf})")
municipio = input("   Digite o nome do município: ").strip().upper()

# 3.5 Modelo do Veículo
print(f"\n5️⃣  MODELO DO VEÍCULO")
print(f"   Digite parte do nome do modelo para buscar")
print(f"   (Exemplo: 'GOL', 'CIVIC', 'COROLLA')")

busca_modelo = input("\n   Buscar modelo: ").strip().upper()

# Filtrar modelos
modelos_filtrados = [m for m in modelos_disponiveis if busca_modelo in m]

if len(modelos_filtrados) == 0:
    print("\n   ⚠️  Nenhum modelo encontrado. Usando primeiro modelo disponível.")
    modelo_veiculo = modelos_disponiveis[0]
else:
    print(f"\n   Modelos encontrados ({len(modelos_filtrados)}):")
    for i, modelo in enumerate(modelos_filtrados[:20], 1):
        indice = dict_susep[modelo]
        print(f"   {i:2d}. {modelo[:50]:<50} (Índice: {indice:.2f}%)")
    
    if len(modelos_filtrados) > 20:
        print(f"   ... e mais {len(modelos_filtrados) - 20} modelos")
    
    opcao_modelo = input("\n   Escolha o número do modelo: ")
    try:
        idx = int(opcao_modelo) - 1
        modelo_veiculo = modelos_filtrados[idx]
    except:
        modelo_veiculo = modelos_filtrados[0]

# 3.6 Valor do Veículo (FIPE)
print(f"\n6️⃣  VALOR DO VEÍCULO (Tabela FIPE)")
valor_veiculo = input("   Digite o valor aproximado (R$): ").strip()
try:
    valor_veiculo = float(valor_veiculo.replace(',', '.').replace('R$', '').strip())
except:
    valor_veiculo = 50000.00  # Valor padrão

# ==============================================================================
# 4. CALCULAR PREÇO DO SEGURO
# ==============================================================================

print("\n" + "=" * 80)
print("CALCULANDO PREÇO DO SEGURO...")
print("=" * 80)

# 4.1 Preparar dados para o modelo ML
cliente_data = pd.DataFrame([{
    'faixa_idade': faixa_idade,
    'genero': genero,
    'municipio': municipio,
    'regiao': regiao,
    'uf': uf
}])

# 4.2 Fazer predição com modelo ML
probabilidades = modelo.predict_proba(cliente_data)[0]
prob_risco_baixo = probabilidades[0]
prob_risco_grave = probabilidades[1]

print(f"\n📊 Análise de Risco (Modelo ML):")
print(f"   Probabilidade de Risco Baixo:  {prob_risco_baixo*100:.2f}%")
print(f"   Probabilidade de Risco Grave:  {prob_risco_grave*100:.2f}%")

# 4.3 Obter índice SUSEP
indice_susep = dict_susep[modelo_veiculo]
print(f"\n🚗 Índice de Roubo/Furto do Veículo (SUSEP): {indice_susep:.2f}%")

# 4.4 Calcular multiplicadores

# Multiplicador baseado no modelo ML (quanto maior o risco, maior o preço)
# Usando uma escala de 0.8 a 2.0
mult_ml = 0.8 + (prob_risco_grave * 1.2)

# Multiplicador baseado no SUSEP
# Índice de 0% = mult 1.0, Índice de 100% = mult 2.0
mult_susep = 1.0 + (indice_susep / 100)

# Multiplicador por idade
if 'ENTRE 18 E 24 ANOS' in faixa_idade:
    mult_idade = FATOR_IDADE_JOVEM
    justificativa_idade = "Motorista jovem (maior risco estatístico)"
elif 'ACIMA DE 64 ANOS' in faixa_idade:
    mult_idade = 1.1
    justificativa_idade = "Motorista idoso (risco moderado)"
elif any(x in faixa_idade for x in ['ENTRE 30', 'ENTRE 35', 'ENTRE 40', 'ENTRE 45']):
    mult_idade = FATOR_IDADE_EXPERIENTE
    justificativa_idade = "Motorista experiente (menor risco)"
else:
    mult_idade = 1.0
    justificativa_idade = "Faixa etária padrão"

# Multiplicador por gênero
mult_genero = FATOR_GENERO_MASCULINO if genero == 'MASCULINO' else FATOR_GENERO_FEMININO
justificativa_genero = "Maior sinistralidade" if genero == 'MASCULINO' else "Sinistralidade padrão"

# Multiplicador por valor do veículo (quanto mais caro, maior o seguro)
# Usar uma proporção do valor (ex: 3% ao ano)
mult_valor = (valor_veiculo * 0.03) / PRECO_BASE

# 4.5 Calcular preço final
preco_base_calculado = PRECO_BASE * mult_valor
preco_com_risco_ml = preco_base_calculado * mult_ml
preco_com_susep = preco_com_risco_ml * mult_susep
preco_com_idade = preco_com_susep * mult_idade
preco_com_genero = preco_com_idade * mult_genero

# Aplicar desconto promocional
preco_sem_desconto = preco_com_genero
preco_final = preco_sem_desconto * DESCONTO_PROMOCIONAL
desconto_valor = preco_sem_desconto - preco_final

# ==============================================================================
# 5. APRESENTAR RESULTADO
# ==============================================================================

print("\n" + "=" * 80)
print("💰 PROPOSTA DE SEGURO")
print("=" * 80)

print(f"\n📋 DADOS DO CLIENTE:")
print(f"   Nome: [A preencher]")
print(f"   Idade: {faixa_idade}")
print(f"   Gênero: {genero}")
print(f"   Localização: {municipio} - {uf} ({regiao})")
print(f"   Veículo: {modelo_veiculo}")
print(f"   Valor do Veículo: R$ {valor_veiculo:,.2f}")

print(f"\n📊 ANÁLISE DE RISCO:")
print(f"   ▸ Risco da Localização (ML): {prob_risco_grave*100:.2f}% de risco grave")
print(f"   ▸ Índice de Roubo/Furto (SUSEP): {indice_susep:.2f}%")
print(f"   ▸ Perfil do Condutor: {justificativa_idade}, {justificativa_genero}")

print(f"\n💵 COMPOSIÇÃO DO PREÇO:")
print(f"   Preço Base (3% do valor do veículo): R$ {preco_base_calculado:,.2f}")
print(f"   + Risco Localização (x{mult_ml:.2f}):    R$ {preco_com_risco_ml:,.2f}")
print(f"   + Risco Veículo (x{mult_susep:.2f}):     R$ {preco_com_susep:,.2f}")
print(f"   + Perfil Idade (x{mult_idade:.2f}):      R$ {preco_com_idade:,.2f}")
print(f"   + Perfil Gênero (x{mult_genero:.2f}):    R$ {preco_com_genero:,.2f}")
print(f"   ─────────────────────────────────────")
print(f"   Subtotal:                        R$ {preco_sem_desconto:,.2f}")
print(f"   🎁 Desconto Promocional (15%):   -R$ {desconto_valor:,.2f}")
print(f"   ─────────────────────────────────────")
print(f"   ✨ PREÇO FINAL (12 meses):       R$ {preco_final:,.2f}")
print(f"   📅 Valor Mensal (12x):           R$ {preco_final/12:,.2f}")

# Classificação de risco
if prob_risco_grave < 0.1:
    classificacao = "BAIXO ✓"
    cor = "verde"
elif prob_risco_grave < 0.3:
    classificacao = "MÉDIO ⚠"
    cor = "amarelo"
else:
    classificacao = "ALTO 🔴"
    cor = "vermelho"

print(f"\n🎯 CLASSIFICAÇÃO DE RISCO: {classificacao}")

print("\n" + "=" * 80)
print("📝 OBSERVAÇÕES:")
print("=" * 80)
print("""
✓ Este valor é válido por 30 dias
✓ Cobertura completa: colisão, roubo, furto, terceiros
✓ Assistência 24h incluída
✓ Carro reserva em caso de sinistro
✓ Proteção contra fenômenos da natureza
✓ Desconto de 15% para pagamento anual à vista
""")

print("\n" + "=" * 80)
print("CÁLCULO CONCLUÍDO! ✅")
print("=" * 80)

# ==============================================================================
# 6. SALVAR PROPOSTA (OPCIONAL)
# ==============================================================================

salvar = input("\n💾 Deseja salvar esta proposta? (s/n): ").strip().lower()

if salvar == 's':
    proposta = {
        'faixa_idade': faixa_idade,
        'genero': genero,
        'municipio': municipio,
        'uf': uf,
        'regiao': regiao,
        'modelo_veiculo': modelo_veiculo,
        'valor_veiculo': valor_veiculo,
        'prob_risco_grave': prob_risco_grave,
        'indice_susep': indice_susep,
        'preco_final': preco_final,
        'preco_mensal': preco_final/12,
        'classificacao_risco': classificacao
    }
    
    df_proposta = pd.DataFrame([proposta])
    df_proposta.to_csv('Treinados/proposta_seguro.csv', index=False)
    print("\n✓ Proposta salva em: Treinados/proposta_seguro.csv")

print("\n🎉 Obrigado por usar nosso sistema de precificação!")
