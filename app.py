"""
APLICAÇÃO STREAMLIT PARA PREVISÃO ACADÉMICA
ISCIM - Instituto Superior de Comunicação e Imagem de Moçambique
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import traceback
import base64

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="ISCIM | Previsão Académica",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================

def get_logo_path():
    possible_paths = ["logo.png", "logo.jpg", "iscim_logo.png", "assets/logo.png"]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

@st.cache_resource
def load_model():
    try:
        model_paths = ["models/modelo_rf.pkl", "modelo_rf.pkl"]
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path is None:
            return None, None, None
        
        model = joblib.load(model_path)
        scaler = joblib.load("models/scaler.pkl" if os.path.exists("models/scaler.pkl") else "scaler.pkl")
        features = joblib.load("models/features.pkl" if os.path.exists("models/features.pkl") else "features.pkl")
        
        return model, scaler, features
        
    except Exception as e:
        st.error(f"❌ Erro ao carregar modelo: {str(e)}")
        return None, None, None

def prepare_input(age, studytime, failures, absences, medu, fedu, 
                  sex, internet, famsup, activities, features_list):
    
    input_data = {col: 0 for col in features_list}
    
    if 'age' in input_data:
        input_data['age'] = age
    if 'studytime' in input_data:
        input_data['studytime'] = studytime
    if 'failures' in input_data:
        input_data['failures'] = failures
    if 'absences' in input_data:
        input_data['absences'] = absences
    if 'Medu' in input_data:
        input_data['Medu'] = medu
    if 'Fedu' in input_data:
        input_data['Fedu'] = fedu
    
    for col in features_list:
        if col == 'sex_M':
            input_data[col] = 1 if sex == "Masculino" else 0
        elif col == 'internet_yes':
            input_data[col] = 1 if internet == "Sim" else 0
        elif col == 'famsup_yes':
            input_data[col] = 1 if famsup == "Sim" else 0
        elif col == 'activities_yes':
            input_data[col] = 1 if activities == "Sim" else 0
    
    df_input = pd.DataFrame([input_data])
    df_input = df_input[features_list]
    
    return df_input

def calculate_profile_metrics(studytime, failures, absences, age):
    study_score = int((studytime / 4) * 100)
    history_score = int(max(0, min(100, (1 - failures / 4) * 100)))
    attendance_score = int(max(0, min(100, (1 - absences / 50) * 100)))
    total_score = int((study_score * 0.3 + history_score * 0.4 + attendance_score * 0.3))
    
    return study_score, history_score, attendance_score, total_score

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
    /* Main container */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Header styling - APENAS LOGO */
    .logo-header {
        text-align: center;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    .logo-img {
        max-height: 80px;
        width: auto;
    }
    
    /* Title abaixo do logo */
    .app-title {
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .app-title h1 {
        font-size: 1.8rem;
        color: #8B5E3C;
        margin: 0;
    }
    
    .app-title p {
        font-size: 0.85rem;
        color: #B8865A;
        margin: 0.5rem 0 0 0;
    }
    
    /* Cards */
    .card {
        background-color: white;
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        border: 1px solid #e0d5c8;
    }
    
    .card-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #8B5E3C;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #f0e0d0;
        padding-bottom: 0.5rem;
    }
    
    /* Result cards */
    .result-approved {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 4px solid #4CAF50;
    }
    
    .result-failed {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        border-left: 4px solid #f44336;
    }
    
    .result-card {
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    /* Stats */
    .stat-box {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .stat-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #666;
        font-weight: 600;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
    }
    
    .stat-approve {
        color: #4CAF50;
    }
    
    .stat-fail {
        color: #f44336;
    }
    
    /* Progress bars */
    .progress-container {
        background: #e0e0e0;
        border-radius: 10px;
        height: 8px;
        margin: 0.5rem 0;
        overflow: hidden;
    }
    
    .progress-fill-approve {
        background: linear-gradient(90deg, #4CAF50, #81C784);
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    .progress-fill-fail {
        background: linear-gradient(90deg, #f44336, #ef9a9a);
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    /* Badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 1rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    
    .badge-excellent {
        background: #e8f5e9;
        color: #2e7d32;
    }
    
    .badge-moderate {
        background: #fff3e0;
        color: #ef6c00;
    }
    
    .badge-risk {
        background: #ffebee;
        color: #c62828;
    }
    
    /* Metric bars */
    .metric-row {
        margin-bottom: 1rem;
    }
    
    .metric-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        margin-bottom: 0.25rem;
    }
    
    .metric-bar {
        background: #e0e0e0;
        border-radius: 8px;
        height: 6px;
        overflow: hidden;
    }
    
    .metric-fill {
        background: linear-gradient(90deg, #D4A574, #8B5E3C);
        height: 100%;
        border-radius: 8px;
        transition: width 0.5s ease;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 1.5rem;
        margin-top: 2rem;
        color: #999;
        font-size: 0.75rem;
        border-top: 1px solid #e0d5c8;
    }
    
    /* Divisor */
    .divider {
        text-align: center;
        margin: 1.5rem 0;
        position: relative;
    }
    
    .divider span {
        background: #f5f5f5;
        padding: 0 1rem;
        font-size: 0.7rem;
        color: #999;
        text-transform: uppercase;
        font-weight: 600;
    }
    
    .divider::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 0;
        right: 0;
        height: 1px;
        background: #e0d5c8;
        z-index: -1;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# CARREGAR MODELO
# =========================================================
model, scaler, features = load_model()

if model is None:
    st.error("❌ Modelo não encontrado!")
    st.info("💡 Execute 'python treinar_rf.py' primeiro para treinar o modelo.")
    st.stop()

# =========================================================
# HEADER - SOMENTE O LOGO
# =========================================================
logo_path = get_logo_path()

if logo_path:
    try:
        with open(logo_path, "rb") as img_file:
            img_data = base64.b64encode(img_file.read()).decode()
        st.markdown(f"""
        <div class="logo-header">
            <img src="data:image/png;base64,{img_data}" class="logo-img" alt="Logo ISCIM">
        </div>
        """, unsafe_allow_html=True)
    except:
        # Se não conseguir carregar a imagem, mostra apenas um ícone
        st.markdown("""
        <div class="logo-header">
            <div style="font-size: 4rem;">🎓</div>
        </div>
        """, unsafe_allow_html=True)
else:
    # Se não encontrar o arquivo de logo, mostra apenas um ícone
    st.markdown("""
    <div class="logo-header">
        <div style="font-size: 4rem;">🎓</div>
    </div>
    """, unsafe_allow_html=True)

# Título da aplicação
st.markdown("""
<div class="app-title">
    <h1>Previsão de Desempenho Académico</h1>
    <p>Sistema preditivo baseado em Inteligência Artificial para análise de padrões de aprovação estudantil</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# FORMULÁRIO
# =========================================================

st.markdown('<div class="card"><div class="card-title">Dados do Estudante</div>', unsafe_allow_html=True)

# Perfil Pessoal
st.markdown('<div class="divider"><span> Perfil Pessoal</span></div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Idade", 15, 35, 22)
with col2:
    sex = st.selectbox("Género", ["Masculino", "Feminino"])

# Histórico Académico
st.markdown('<div class="divider"><span> Histórico Académico</span></div>', unsafe_allow_html=True)

studytime = st.slider("Horas de estudo semanais", 1, 4, 3,
                      help="1: <2h | 2: 2-5h | 3: 5-10h | 4: >10h")

col1, col2 = st.columns(2)
with col1:
    failures = st.slider("Reprovações anteriores", 0, 4, 0)
with col2:
    absences = st.slider("Faltas no semestre", 0, 50, 10)

# Contexto Familiar
st.markdown('<div class="divider"><span> Contexto Familiar</span></div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    medu = st.selectbox("Educação da mãe",
                       options=[0, 1, 2, 3, 4],
                       format_func=lambda x: ["Nenhum", "Primário", "Secundário", "Superior", "Pós-graduação"][x])
with col2:
    fedu = st.selectbox("Educação do pai",
                       options=[0, 1, 2, 3, 4],
                       format_func=lambda x: ["Nenhum", "Primário", "Secundário", "Superior", "Pós-graduação"][x])

col1, col2, col3 = st.columns(3)
with col1:
    internet = st.selectbox("Internet em casa", ["Sim", "Não"])
with col2:
    famsup = st.selectbox("Apoio familiar", ["Sim", "Não"])
with col3:
    activities = st.selectbox("Atividades extra", ["Sim", "Não"])

st.markdown('</div>', unsafe_allow_html=True)

# Botão
predict = st.button(" ANALISAR DESEMPENHO", use_container_width=True)

# =========================================================
# RESULTADO
# =========================================================
if predict:
    try:
        # Processamento
        df_input = prepare_input(age, studytime, failures, absences, medu, fedu,
                                sex, internet, famsup, activities, features)
        df_scaled = scaler.transform(df_input)
        prob = model.predict_proba(df_scaled)[0][1]
        approved = prob >= 0.5
        
        approval_pct = int(prob * 100)
        rejection_pct = 100 - approval_pct
        study_score, history_score, attendance_score, total_score = calculate_profile_metrics(
            studytime, failures, absences, age
        )
        
        # Card de Resultado
        result_class = "result-approved" if approved else "result-failed"
        result_icon = "✅" if approved else "❌"
        result_title = "APROVADO" if approved else "REPROVADO"
        result_desc = "Alta probabilidade de conclusão bem-sucedida" if approved else "Recomenda-se acompanhamento pedagógico"
        
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📊 Resultado da Análise</div>
            <div class="result-card {result_class}">
                <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1.5rem;">
                    <div style="font-size: 3rem;">{result_icon}</div>
                    <div>
                        <h3 style="margin: 0; color: {'#2E7D32' if approved else '#C62828'};">{result_title}</h3>
                        <p style="margin: 0; color: #666;">{result_desc}</p>
                    </div>
                </div>
        """, unsafe_allow_html=True)
        
        # Stats
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Aprovação</div>
                <div class="stat-value stat-approve">{approval_pct}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Reprovação</div>
                <div class="stat-value stat-fail">{rejection_pct}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Progress bar
        fill_class = "progress-fill-approve" if approved else "progress-fill-fail"
        st.markdown(f"""
        <div style="margin: 1rem 0;">
            <div class="progress-container">
                <div class="{fill_class}" style="width: {approval_pct}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Badge
        if total_score >= 70:
            badge_class = "badge-excellent"
            badge_text = " Perfil Académico Excelente"
        elif total_score >= 50:
            badge_class = "badge-moderate"
            badge_text = "Perfil Académico Moderado"
        else:
            badge_class = "badge-risk"
            badge_text = " Necessita Atenção"
        
        st.markdown(f'<div class="badge {badge_class}" style="margin: 0.5rem 0;">{badge_text}</div>', unsafe_allow_html=True)
        
        # Métricas detalhadas
        st.markdown("""
        <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid #e0d5c8;">
        """, unsafe_allow_html=True)
        
        # Dedicação ao estudo
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-header">
                <span> Dedicação ao estudo</span>
                <span><strong>{study_score}%</strong></span>
            </div>
            <div class="metric-bar">
                <div class="metric-fill" style="width: {study_score}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Histórico académico
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-header">
                <span> Histórico académico</span>
                <span><strong>{history_score}%</strong></span>
            </div>
            <div class="metric-bar">
                <div class="metric-fill" style="width: {history_score}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Assiduidade
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-header">
                <span> Assiduidade</span>
                <span><strong>{attendance_score}%</strong></span>
            </div>
            <div class="metric-bar">
                <div class="metric-fill" style="width: {attendance_score}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div></div></div>", unsafe_allow_html=True)
        
        # Informações técnicas
        with st.expander("🔧 Informações Técnicas"):
            st.markdown(f"""
            - **Modelo**: Random Forest
            - **Probabilidade**: {prob:.4f} ({approval_pct:.1f}%)
            - **Limiar**: 0.5 (50%)
            - **Features**: {len(features)}
            """)
        
    except Exception as e:
        st.error(f"❌ Erro: {str(e)}")
        st.code(traceback.format_exc())

else:
    # Estado inicial
    st.markdown("""
    <div class="card">
        <div class="card-title"> Resultado da Análise</div>
        <div style="text-align: center; padding: 2rem;">
            <div style="font-size: 4rem; margin-bottom: 1rem;"></div>
            <h3 style="color: #A0704E;">Aguardando dados</h3>
            <p style="color: #999;">Preencha o formulário acima e clique em "Analisar Desempenho"</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    <strong>ISCIM</strong> · Instituto Superior de Comunicação e Imagem de Moçambique<br>
    Sistema de Inteligência Académica · Previsão de Desempenho Estudantil
</div>
""", unsafe_allow_html=True)