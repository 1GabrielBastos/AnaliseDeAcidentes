"""
Backend Flask para Sistema de Precificação de Seguro de Carro
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import os
import sys

# Adicionar o diretório pai ao path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
CORS(app)

# ==============================================================================
# CARREGAR MODELO E DADOS NA INICIALIZAÇÃO
# ==============================================================================

print("🚀 Iniciando Sistema de Precificação de Seguros...")

# Caminhos relativos
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO_PATH = os.path.join(BASE_DIR, 'Treinados', 'modelo_risco_seguro.pkl')
SUSEP_PATH = os.path.join(BASE_DIR, 'Sinistro_Carros', 'SUSESP_MARCAS_SINISTROS_ROUBOSeFURTOS.xlsx')

# Carregar modelo
print("📂 Carregando modelo de ML...")
modelo = joblib.load(MODELO_PATH)
print("✓ Modelo carregado!")

# Carregar dados SUSEP
print("📂 Carregando dados SUSEP...")
df_susep = pd.read_excel(SUSEP_PATH, sheet_name='Planilha2')
print("✓ Dados SUSEP carregados!")

# Criar dicionário de modelos
dict_susep = {}
modelos_lista = []
for _, row in df_susep.iterrows():
    modelo_nome = str(row['Modelo']).strip().upper()
    indice_roubo = float(row['(*) Índice de Roubos/Furtos (%)'])
    dict_susep[modelo_nome] = indice_roubo
    modelos_lista.append({
        'nome': modelo_nome,
        'indice': indice_roubo
    })

modelos_lista = sorted(modelos_lista, key=lambda x: x['nome'])

print(f"✓ {len(modelos_lista)} modelos de veículos disponíveis")
print("🎉 Sistema pronto!\n")

# ==============================================================================
# CONFIGURAÇÕES DE CÁLCULO
# ==============================================================================

PRECO_BASE = 1500.00
FATOR_IDADE_JOVEM = 1.3
FATOR_IDADE_EXPERIENTE = 0.9
FATOR_GENERO_MASCULINO = 1.1
FATOR_GENERO_FEMININO = 1.0
DESCONTO_PROMOCIONAL = 0.85

ESTADOS = {
    'AC': ('NORTE', 'Acre'),
    'AL': ('NORDESTE', 'Alagoas'),
    'AM': ('NORTE', 'Amazonas'),
    'BA': ('NORDESTE', 'Bahia'),
    'CE': ('NORDESTE', 'Ceará'),
    'DF': ('CENTRO-OESTE', 'Distrito Federal'),
    'ES': ('SUDESTE', 'Espírito Santo'),
    'GO': ('CENTRO-OESTE', 'Goiás'),
    'MA': ('NORDESTE', 'Maranhão'),
    'MG': ('SUDESTE', 'Minas Gerais'),
    'MS': ('CENTRO-OESTE', 'Mato Grosso do Sul'),
    'MT': ('CENTRO-OESTE', 'Mato Grosso'),
    'PA': ('NORTE', 'Pará'),
    'PB': ('NORDESTE', 'Paraíba'),
    'PE': ('NORDESTE', 'Pernambuco'),
    'PI': ('NORDESTE', 'Piauí'),
    'PR': ('SUL', 'Paraná'),
    'RJ': ('SUDESTE', 'Rio de Janeiro'),
    'RN': ('NORDESTE', 'Rio Grande do Norte'),
    'RO': ('NORTE', 'Rondônia'),
    'RR': ('NORTE', 'Roraima'),
    'RS': ('SUL', 'Rio Grande do Sul'),
    'SC': ('SUL', 'Santa Catarina'),
    'SE': ('NORDESTE', 'Sergipe'),
    'SP': ('SUDESTE', 'São Paulo'),
    'TO': ('NORTE', 'Tocantins')
}

# ==============================================================================
# ROTAS
# ==============================================================================

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/estatisticas')
def estatisticas():
    """Página de estatísticas e análises"""
    # Carregar dados das estatísticas
    import json
    stats_path = os.path.join(os.path.dirname(__file__), 'static', 'dados', 'estatisticas.json')
    graficos_path = os.path.join(os.path.dirname(__file__), 'static', 'dados', 'dados_graficos.json')
    
    with open(stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)
    
    with open(graficos_path, 'r', encoding='utf-8') as f:
        graficos = json.load(f)
    
    return render_template('estatisticas.html', stats=stats, graficos=graficos)

@app.route('/api/modelos', methods=['GET'])
def get_modelos():
    """Retorna lista de modelos disponíveis"""
    busca = request.args.get('busca', '').upper()
    
    if busca:
        modelos_filtrados = [m for m in modelos_lista if busca in m['nome']]
    else:
        modelos_filtrados = modelos_lista
    
    return jsonify({
        'success': True,
        'modelos': modelos_filtrados[:50]  # Limitar a 50 resultados
    })

@app.route('/api/calcular', methods=['POST'])
def calcular_seguro():
    """Calcula o preço do seguro"""
    try:
        dados = request.json
        
        # Validar dados
        campos_obrigatorios = ['faixa_idade', 'genero', 'uf', 'municipio', 'modelo_veiculo', 'valor_veiculo']
        for campo in campos_obrigatorios:
            if campo not in dados:
                return jsonify({
                    'success': False,
                    'error': f'Campo obrigatório ausente: {campo}'
                }), 400
        
        # Extrair dados
        faixa_idade = dados['faixa_idade']
        genero = dados['genero']
        uf = dados['uf'].upper()
        municipio = dados['municipio'].upper()
        modelo_veiculo = dados['modelo_veiculo'].upper()
        valor_veiculo = float(dados['valor_veiculo'])
        
        # Obter região
        regiao, nome_estado = ESTADOS.get(uf, ('SUDESTE', 'Desconhecido'))
        
        # Preparar dados para o modelo ML
        cliente_data = pd.DataFrame([{
            'faixa_idade': faixa_idade,
            'genero': genero,
            'municipio': municipio,
            'regiao': regiao,
            'uf': uf
        }])
        
        # Fazer predição
        probabilidades = modelo.predict_proba(cliente_data)[0]
        prob_risco_baixo = float(probabilidades[0])
        prob_risco_grave = float(probabilidades[1])
        
        # Obter índice SUSEP
        if modelo_veiculo not in dict_susep:
            return jsonify({
                'success': False,
                'error': 'Modelo de veículo não encontrado'
            }), 400
        
        indice_susep = dict_susep[modelo_veiculo]
        
        # Calcular multiplicadores
        mult_ml = 0.8 + (prob_risco_grave * 1.2)
        mult_susep = 1.0 + (indice_susep / 100)
        
        # Multiplicador por idade
        if 'ENTRE 18 E 24 ANOS' in faixa_idade:
            mult_idade = FATOR_IDADE_JOVEM
            justificativa_idade = "Motorista jovem"
        elif 'ACIMA DE 64 ANOS' in faixa_idade:
            mult_idade = 1.1
            justificativa_idade = "Motorista idoso"
        elif any(x in faixa_idade for x in ['ENTRE 30', 'ENTRE 35', 'ENTRE 40', 'ENTRE 45']):
            mult_idade = FATOR_IDADE_EXPERIENTE
            justificativa_idade = "Motorista experiente"
        else:
            mult_idade = 1.0
            justificativa_idade = "Faixa etária padrão"
        
        # Multiplicador por gênero
        mult_genero = FATOR_GENERO_MASCULINO if genero == 'MASCULINO' else FATOR_GENERO_FEMININO
        
        # Cálculo do preço
        preco_base_calculado = PRECO_BASE * (valor_veiculo * 0.03 / PRECO_BASE)
        preco_com_risco_ml = preco_base_calculado * mult_ml
        preco_com_susep = preco_com_risco_ml * mult_susep
        preco_com_idade = preco_com_susep * mult_idade
        preco_com_genero = preco_com_idade * mult_genero
        
        preco_sem_desconto = preco_com_genero
        preco_final = preco_sem_desconto * DESCONTO_PROMOCIONAL
        desconto_valor = preco_sem_desconto - preco_final
        
        # Classificação de risco
        if prob_risco_grave < 0.1:
            classificacao = "BAIXO"
            cor = "success"
        elif prob_risco_grave < 0.3:
            classificacao = "MÉDIO"
            cor = "warning"
        else:
            classificacao = "ALTO"
            cor = "danger"
        
        # Retornar resultado
        return jsonify({
            'success': True,
            'resultado': {
                'cliente': {
                    'faixa_idade': faixa_idade,
                    'genero': genero,
                    'localizacao': f"{municipio} - {uf} ({regiao})",
                    'veiculo': modelo_veiculo,
                    'valor_veiculo': valor_veiculo
                },
                'analise': {
                    'prob_risco_grave': prob_risco_grave * 100,
                    'prob_risco_baixo': prob_risco_baixo * 100,
                    'indice_susep': indice_susep,
                    'classificacao': classificacao,
                    'cor': cor,
                    'justificativa_idade': justificativa_idade
                },
                'preco': {
                    'base': preco_base_calculado,
                    'com_risco_ml': preco_com_risco_ml,
                    'com_susep': preco_com_susep,
                    'com_idade': preco_com_idade,
                    'com_genero': preco_com_genero,
                    'subtotal': preco_sem_desconto,
                    'desconto': desconto_valor,
                    'final': preco_final,
                    'mensal': preco_final / 12
                },
                'multiplicadores': {
                    'ml': mult_ml,
                    'susep': mult_susep,
                    'idade': mult_idade,
                    'genero': mult_genero
                }
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/estados', methods=['GET'])
def get_estados():
    """Retorna lista de estados"""
    estados_lista = [
        {'uf': uf, 'nome': nome, 'regiao': regiao}
        for uf, (regiao, nome) in ESTADOS.items()
    ]
    return jsonify({
        'success': True,
        'estados': sorted(estados_lista, key=lambda x: x['nome'])
    })

# ==============================================================================
# INICIAR SERVIDOR
# ==============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("🌐 SERVIDOR WEB INICIADO")
    print("=" * 80)
    print("\n📱 Acesse: http://localhost:5000")
    print("\n⚠️  Para parar o servidor, pressione CTRL+C\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
