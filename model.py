"""
TREINAMENTO DO MODELO RANDOM FOREST PARA PREVISÃO ACADÉMICA
ISCIM - Instituto Superior de Comunicação e Imagem de Moçambique
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.utils import resample

# =========================================================
# CONFIGURAÇÕES
# =========================================================
print("=" * 70)
print("🎓 SISTEMA DE PREVISÃO ACADÉMICA - ISCIM")
print("=" * 70)
print(f"📅 Início: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# =========================================================
# 1. CARREGAR DADOS
# =========================================================
print("📊 1. CARREGANDO DADOS...")
print("-" * 50)

# Verificar se o arquivo existe
if not os.path.exists("student-mat.csv"):
    print("❌ ERRO: Arquivo 'student-mat.csv' não encontrado!")
    print("💡 Certifique-se que o arquivo está na mesma pasta do script.")
    exit()

# Carregar dados
df = pd.read_csv("student-mat.csv", sep=";")
print(f"✅ Dados carregados: {df.shape[0]} registros, {df.shape[1]} colunas")

# =========================================================
# 2. PREPARAR TARGET (VARIÁVEL ALVO)
# =========================================================
print("\n🎯 2. PREPARANDO VARIÁVEL ALVO...")
print("-" * 50)

# Criar target: Aprovado se nota final (G3) >= 10
df["passou"] = df["G3"].apply(lambda x: 1 if x >= 10 else 0)

# Remover notas (evitar data leakage)
df = df.drop(["G1", "G2", "G3"], axis=1)

print(f"✅ Aprovados: {(df['passou'] == 1).sum()} ({((df['passou'] == 1).sum() / len(df)) * 100:.1f}%)")
print(f"❌ Reprovados: {(df['passou'] == 0).sum()} ({((df['passou'] == 0).sum() / len(df)) * 100:.1f}%)")

# =========================================================
# 3. DIVISÃO TREINO/TESTE
# =========================================================
print("\n🔄 3. DIVIDINDO DADOS EM TREINO E TESTE...")
print("-" * 50)

X = df.drop("passou", axis=1)
y = df["passou"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y  # Mantém proporção das classes
)

print(f"📚 Treino: {X_train.shape[0]} registros ({X_train.shape[0]/len(df)*100:.0f}%)")
print(f"🧪 Teste: {X_test.shape[0]} registros ({X_test.shape[0]/len(df)*100:.0f}%)")

# =========================================================
# 4. ONE-HOT ENCODING (Converter variáveis categóricas)
# =========================================================
print("\n🔄 4. APLICANDO ONE-HOT ENCODING...")
print("-" * 50)

# Aplicar encoding nos dados de treino
X_train_encoded = pd.get_dummies(X_train, drop_first=True)

# Aplicar encoding nos dados de teste e alinhar colunas
X_test_encoded = pd.get_dummies(X_test, drop_first=True)

# Garantir que teste tenha as mesmas colunas que treino
X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

print(f"✅ Features criadas: {X_train_encoded.shape[1]}")

# Mostrar primeiras features
print("\n📋 Exemplo das primeiras features:")
for i, col in enumerate(X_train_encoded.columns[:15]):
    print(f"   {i+1}. {col}")
if len(X_train_encoded.columns) > 15:
    print(f"   ... e mais {len(X_train_encoded.columns)-15} features")

# =========================================================
# 5. BALANCEAMENTO DOS DADOS (Opcional, melhora performance)
# =========================================================
print("\n⚖️ 5. BALANCEANDO DADOS DE TREINO...")
print("-" * 50)

# Combinar features e target
train_data = pd.concat([X_train_encoded, y_train], axis=1)

# Separar classes
df_majority = train_data[train_data.passou == 1]  # Aprovados
df_minority = train_data[train_data.passou == 0]  # Reprovados

# Upsample da classe minoritária (reprovados)
df_minority_upsampled = resample(
    df_minority,
    replace=True,                      # Amostragem com reposição
    n_samples=len(df_majority),        # Igualar ao número de aprovados
    random_state=42
)

# Combinar dados balanceados
df_balanced = pd.concat([df_majority, df_minority_upsampled])

# Separar X e y novamente
X_train_balanced = df_balanced.drop("passou", axis=1)
y_train_balanced = df_balanced["passou"]

print(f"✅ Dados balanceados: {X_train_balanced.shape[0]} registros")
print(f"   Aprovados: {(y_train_balanced == 1).sum()}")
print(f"   Reprovados: {(y_train_balanced == 0).sum()}")

# =========================================================
# 6. NORMALIZAÇÃO DOS DADOS
# =========================================================
print("\n📏 6. NORMALIZANDO DADOS...")
print("-" * 50)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test_encoded)

print("✅ Normalização concluída")

# =========================================================
# 7. TREINAR RANDOM FOREST COM OTIMIZAÇÃO
# =========================================================
print("\n🌲 7. TREINANDO RANDOM FOREST...")
print("-" * 50)

# Modelo base
rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)

# Grid de parâmetros para otimização
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

print("🔍 Otimizando hiperparâmetros (Grid Search)...")
print("   Isso pode levar alguns segundos...")

# Grid Search com validação cruzada
grid_search = GridSearchCV(
    rf_base,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train_balanced)

# Melhor modelo
model = grid_search.best_estimator_

print(f"\n✅ Melhores parâmetros encontrados:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")

print(f"\n✅ Melhor acurácia (validação cruzada): {grid_search.best_score_:.2%}")

# =========================================================
# 8. AVALIAÇÃO DO MODELO
# =========================================================
print("\n📊 8. AVALIANDO MODELO...")
print("-" * 50)

# Predições
y_pred = model.predict(X_test_scaled)
y_pred_prob = model.predict_proba(X_test_scaled)[:, 1]

# Métricas
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_prob)

print(f"\n📈 MÉTRICAS PRINCIPAIS:")
print(f"   ✅ Acurácia: {accuracy:.2%}")
print(f"   📊 AUC-ROC: {auc:.4f}")

print("\n📋 RELATÓRIO DE CLASSIFICAÇÃO:")
print(classification_report(y_test, y_pred, target_names=["Reprovado", "Aprovado"]))

print("\n📊 MATRIZ DE CONFUSÃO:")
cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm, 
                   index=["Real: Reprovado", "Real: Aprovado"],
                   columns=["Previsto: Reprovado", "Previsto: Aprovado"]))

print(f"\n🔍 ANÁLISE DA MATRIZ:")
print(f"   ✅ Verdadeiros Negativos (reprovado correto): {cm[0,0]}")
print(f"   ❌ Falsos Positivos (reprovado errado): {cm[0,1]}")
print(f"   ❌ Falsos Negativos (aprovado errado): {cm[1,0]}")
print(f"   ✅ Verdadeiros Positivos (aprovado correto): {cm[1,1]}")

# =========================================================
# 9. IMPORTÂNCIA DAS FEATURES
# =========================================================
print("\n🎯 9. FEATURES MAIS IMPORTANTES...")
print("-" * 50)

# Calcular importância
feature_importance = pd.DataFrame({
    'feature': X_train_encoded.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTOP 15 FEATURES MAIS IMPORTANTES:")
for i, row in feature_importance.head(15).iterrows():
    bar = "█" * int(row['importance'] * 50)
    print(f"   {row['feature']:30s} {bar} {row['importance']:.4f}")

# =========================================================
# 10. VALIDAÇÃO CRUZADA
# =========================================================
print("\n🔄 10. VALIDAÇÃO CRUZADA (5-fold)...")
print("-" * 50)

cv_scores = cross_val_score(model, X_train_scaled, y_train_balanced, cv=5, scoring='accuracy')
print(f"✅ Scores por fold: {cv_scores}")
print(f"📊 Média: {cv_scores.mean():.2%} (±{cv_scores.std():.2%})")

# =========================================================
# 11. SALVAR MODELO E COMPONENTES
# =========================================================
print("\n💾 11. SALVANDO MODELO...")
print("-" * 50)

# Criar diretório models se não existir
if not os.path.exists("models"):
    os.makedirs("models")

# Salvar modelo
joblib.dump(model, "models/modelo_rf.pkl")

# Salvar scaler
joblib.dump(scaler, "models/scaler.pkl")

# Salvar features
joblib.dump(X_train_encoded.columns.tolist(), "models/features.pkl")

# Salvar informações do modelo
model_info = {
    'type': 'RandomForest',
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'n_features': len(X_train_encoded.columns),
    'features_list': X_train_encoded.columns.tolist(),
    'accuracy': accuracy,
    'auc': auc,
    'best_params': grid_search.best_params_,
    'n_estimators': model.n_estimators,
    'max_depth': model.max_depth,
    'feature_importance': feature_importance.to_dict(),
    'cv_scores_mean': cv_scores.mean(),
    'cv_scores_std': cv_scores.std()
}
joblib.dump(model_info, "models/model_info.pkl")

# Também salvar na raiz (para compatibilidade)
joblib.dump(model, "modelo_rf.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X_train_encoded.columns.tolist(), "features.pkl")
joblib.dump(model_info, "model_info.pkl")

print("✅ MODELO SALVO COM SUCESSO!")
print("\n📁 Arquivos salvos:")
print("   📍 models/modelo_rf.pkl - Modelo Random Forest")
print("   📍 models/scaler.pkl - Normalizador")
print("   📍 models/features.pkl - Lista de features")
print("   📍 models/model_info.pkl - Informações do modelo")
print("   📍 (cópias também na raiz do projeto)")

# =========================================================
# 12. RELATÓRIO FINAL
# =========================================================
print("\n" + "=" * 70)
print("🎉 TREINAMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 70)
print(f"\n📊 RESUMO FINAL:")
print(f"   ✅ Acurácia do modelo: {accuracy:.2%}")
print(f"   📊 AUC-ROC: {auc:.4f}")
print(f"   🌲 Número de árvores: {model.n_estimators}")
print(f"   📏 Profundidade máxima: {model.max_depth}")
print(f"   🔢 Features utilizadas: {len(X_train_encoded.columns)}")
print(f"\n💡 Para usar o modelo, execute:")
print("   streamlit run app_rf.py")
print()