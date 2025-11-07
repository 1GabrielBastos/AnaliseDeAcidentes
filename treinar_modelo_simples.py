"""
Script simplificado para treinar e salvar o modelo
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

print("Carregando dados...")
dfs = []
for mes in ['202508', '202509', '202510']:
    df = pd.read_csv(f'Tratados/{mes}/Vitimas_DadosAbertos_{mes}12.csv', sep=';')
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)
print(f"Total: {len(df)} registros")

# Criar target
df['risco_grave'] = (df['qtde_obitos'] > 0).astype(int)

# Features
features = ['faixa_idade', 'genero', 'municipio', 'regiao', 'uf']
df_clean = df[features + ['risco_grave']].dropna()

X = df_clean[features]
y = df_clean['risco_grave']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Treinando modelo...")

# Preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('ord', Pipeline([('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), ['faixa_idade']),
    ('nom', Pipeline([('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), ['genero', 'municipio', 'regiao', 'uf'])
])

# Modelo
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

print("Salvando modelo...")
joblib.dump(model, 'Treinados/modelo_risco_seguro.pkl', compress=3)
print("✓ Modelo salvo!")

# Testar carregamento
print("Testando carregamento...")
model_loaded = joblib.load('Treinados/modelo_risco_seguro.pkl')
print("✓ Modelo carregado com sucesso!")
print(f"Tipo: {type(model_loaded)}")
