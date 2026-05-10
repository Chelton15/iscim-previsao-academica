@echo off
echo ========================================
echo ISCIM - Sistema de Previsao Academica
echo ========================================
echo.

if not exist "modelo_rf.pkl" (
    echo Modelo nao encontrado!
    echo Treinando modelo...
    python treinar_rf.py
    echo.
)

echo Iniciando aplicacao Streamlit...
echo.
streamlit run app_rf.py

pause