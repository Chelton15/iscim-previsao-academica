import joblib
import tensorflow as tf

print("=" * 50)
print("VERIFICANDO MODELO")
print("=" * 50)

# Carregar componentes
try:
    model = tf.keras.models.load_model("modelo.h5")
    print("✅ Modelo carregado com sucesso")
    
    scaler = joblib.load("scaler.pkl")
    print("✅ Scaler carregado com sucesso")
    
    features = joblib.load("features.pkl")
    print(f"✅ Features carregadas: {len(features)} features")
    
    # Mostrar primeiras 20 features
    print("\n📋 PRIMEIRAS 20 FEATURES:")
    for i, feat in enumerate(features[:20]):
        print(f"   {i+1}. {feat}")
    
    if len(features) > 20:
        print(f"   ... e mais {len(features)-20} features")
    
    # Resumo do modelo
    print("\n📊 RESUMO DO MODELO:")
    model.summary()
    
    print("\n✅ Verificação concluída com sucesso!")
    
except Exception as e:
    print(f"❌ ERRO: {e}")