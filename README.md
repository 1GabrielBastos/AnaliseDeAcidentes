# 🚗 Sistema de Precificação de Seguro de Carro

Sistema completo de precificação de seguros usando Machine Learning, desenvolvido com dados reais do RENAEST e SUSEP.

## 📊 Visão Geral

Este sistema integra:
- **Modelo de Machine Learning** (ROC AUC: 94.48%)
- **Dados RENAEST** (153.503 registros de acidentes)
- **Dados SUSEP** (499 modelos de veículos)
- **Interface Web** responsiva e moderna
- **Dashboard de Estatísticas** com 10+ gráficos interativos

---

## 🎯 Funcionalidades

### 1. **Simulador de Preços** (`/`)
- Formulário interativo para calcular preço do seguro
- Busca inteligente de modelos de veículos
- Cálculo em tempo real com ML
- Detalhamento completo do preço

### 2. **Dashboard de Estatísticas** (`/estatisticas`)
- **6 Cards de Estatísticas Principais**
- **10 Gráficos Interativos:**
  - Distribuição de Risco por Região
  - Top 10 Estados Mais Perigosos
  - Top 15 Municípios com Maior Risco
  - Distribuição por Faixa Etária
  - Análise por Gênero
  - Curva ROC do Modelo
  - Matriz de Confusão
  - Distribuição de Probabilidades
  - Importância das Features
  - Top 15 Veículos Mais Roubados (SUSEP)

---

## 📁 Estrutura do Projeto

```
TrabalhoFInalPy/
│
├── Tratados/                          # Dados processados do RENAEST
│   ├── 202508/
│   ├── 202509/
│   └── 202510/
│
├── Sinistro_Carros/                   # Dados SUSEP
│   └── SUSESP_MARCAS_SINISTROS_ROUBOSeFURTOS.xlsx
│
├── Treinados/                         # Modelos treinados
│   ├── modelo_risco_seguro.pkl       # Modelo ML (668 KB)
│   ├── modelo_metadata.pkl           # Metadados
│   ├── relatorio_metricas.csv        # Métricas de performance
│   └── relatorio_confusao.csv        # Matriz de confusão
│
├── web_app/                           # Aplicação Web
│   ├── app.py                        # Backend Flask
│   ├── templates/
│   │   ├── index.html                # Simulador
│   │   └── estatisticas.html         # Dashboard
│   └── static/
│       └── graficos/                 # Gráficos HTML
│
├── modelo_classificacao_risco.py     # Script de treinamento
├── gerar_graficos.py                 # Gerador de gráficos
├── relatorio_qualidade_modelo.py    # Relatório de qualidade
├── teste_precificacao.py             # Testes automatizados
└── README.md                         # Este arquivo
```

---

## 🚀 Como Usar

### **Passo 1: Treinar o Modelo** (Opcional - já está treinado)

```bash
python modelo_classificacao_risco.py
```

### **Passo 2: Gerar Gráficos** (Opcional - já foram gerados)

```bash
python gerar_graficos.py
```

### **Passo 3: Iniciar o Servidor Web**

```bash
cd web_app
python app.py
```

### **Passo 4: Acessar no Navegador**

- **Simulador**: http://localhost:5000
- **Estatísticas**: http://localhost:5000/estatisticas

---

## 📊 Qualidade do Modelo

### **Métricas de Performance**

| Métrica | Valor | Classificação |
|---------|-------|---------------|
| **ROC AUC Score** | **94.48%** | ⭐⭐⭐⭐⭐ Excelente |
| **Recall** | **81.00%** | ✅ Muito Bom |
| **Acurácia** | **96.30%** | ✅ Excelente |
| **Precisão** | **40.26%** | ⚠️ Aceitável |
| **F1-Score** | **53.78%** | ✅ Bom |

### **Matriz de Confusão**

```
                PREDITO
           Baixo    Grave
REAL Baixo 28,900    981
     Grave   155    661
```

- ✅ Taxa de Falsos Negativos: 19% (aceitável)
- ✅ Taxa de Falsos Positivos: 3.28% (ótima)

---

## 🔍 Features Mais Importantes

1. **Estado Alagoas (AL)** - 22.91%
2. **Região Norte** - 19.24%
3. **Região Nordeste** - 16.49%
4. **Estado Acre (AC)** - 15.50%
5. **Município Rio Branco** - 14.36%

**Por Categoria:**
- 🗺️ Estado (UF): 38.41%
- 🌍 Região: 35.73%
- 🏙️ Município: 21.60%
- 👤 Idade: 2.79%
- ⚧️ Gênero: 1.45%

---

## 💡 Como Funciona a Precificação

### **Fórmula de Cálculo**

```
Preço Final = Preço Base × Mult. ML × Mult. SUSEP × Mult. Idade × Mult. Gênero × Desconto
```

### **Componentes**

1. **Preço Base**: 3% do valor do veículo
2. **Multiplicador ML**: Baseado na probabilidade de risco (0.8 a 2.0)
3. **Multiplicador SUSEP**: Baseado no índice de roubo/furto do modelo
4. **Multiplicador Idade**: 
   - Jovem (18-24): 1.3x
   - Experiente (30-49): 0.9x
   - Outros: 1.0x
5. **Multiplicador Gênero**:
   - Masculino: 1.1x
   - Feminino: 1.0x
6. **Desconto Promocional**: 15% (0.85x)

---

## 📈 Exemplos de Preços

| Perfil | Veículo | Valor | Anual | Mensal |
|--------|---------|-------|-------|--------|
| Jovem/M/SP | GOL (R$ 45k) | R$ 45.000 | R$ 2.540 | R$ 212 |
| Experiente/F/SP | CIVIC (R$ 95k) | R$ 95.000 | R$ 3.425 | R$ 285 |
| Médio/M/AC | COROLLA (R$ 120k) | R$ 120.000 | R$ 3.369 | R$ 281 |

---

## 🔧 Tecnologias Utilizadas

### **Backend**
- Python 3.13
- Flask (Web Framework)
- Scikit-learn (Machine Learning)
- Pandas (Manipulação de dados)
- Joblib (Serialização do modelo)

### **Visualização**
- Plotly (Gráficos interativos)
- Matplotlib & Seaborn (Visualizações)

### **Frontend**
- HTML5 / CSS3
- JavaScript (Vanilla)
- Design Responsivo

---

## 📚 Fontes de Dados

1. **RENAEST** (Registro Nacional de Acidentes de Trânsito)
   - 153.503 registros de vítimas
   - 3 meses de dados (ago, set, out/2025)
   - Link: [RENAEST Dados Abertos](https://www.gov.br/transportes/pt-br/assuntos/transito/renaest)

2. **SUSEP** (Superintendência de Seguros Privados)
   - 499 modelos de veículos
   - Índices de roubo/furto
   - Link: [SUSEP Estatística](https://www.susep.gov.br/)

---

## 🎓 Insights Principais

### **Regiões Mais Perigosas**
1. Norte (19.24% de importância)
2. Nordeste (16.49% de importância)

### **Estados com Maior Risco**
1. Alagoas (AL) - 22.91%
2. Acre (AC) - 15.50%

### **Perfil de Menor Risco**
- Motoristas entre 30-49 anos
- Gênero: Feminino
- Região: Sul/Sudeste
- Veículos com baixo índice SUSEP

---

## ⚙️ Scripts Disponíveis

| Script | Descrição |
|--------|-----------|
| `modelo_classificacao_risco.py` | Treina o modelo ML completo |
| `gerar_graficos.py` | Gera todos os 10 gráficos interativos |
| `relatorio_qualidade_modelo.py` | Gera relatório detalhado de qualidade |
| `teste_precificacao.py` | Testa o sistema com 3 exemplos |
| `analisar_modelo_treinado.py` | Analisa o modelo treinado |
| `analisar_susep.py` | Analisa dados SUSEP |

---

## 📝 Notas Técnicas

### **Tratamento de Desbalanceamento**
O modelo usa `class_weight='balanced'` no RandomForest para lidar com o desbalanceamento (97.34% risco baixo vs 2.66% risco grave).

### **Pipeline de Pré-processamento**
- `OrdinalEncoder` para faixa_idade
- `OneHotEncoder` para genero, municipio, regiao, uf
- `StandardScaler` para features numéricas (se aplicável)

### **Hiperparâmetros do Modelo**
- `n_estimators=100`
- `max_depth=10`
- `min_samples_split=50`
- `min_samples_leaf=20`
- `class_weight='balanced'`

---

## 🏆 Classificação Final

**🌟🌟🌟🌟🌟 EXCELENTE (5/5 estrelas)**

✅ Modelo de alta qualidade, pronto para uso em produção!

---

## 👨‍💻 Desenvolvedor

Sistema desenvolvido como Trabalho Final de Python
Data: Novembro 2025

---

## 📞 Suporte

Para dúvidas ou sugestões sobre o sistema, consulte a documentação completa nos scripts Python.

---

**🤖 Powered by Machine Learning | 📊 Dados: RENAEST + SUSEP**
