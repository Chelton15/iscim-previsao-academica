@echo off
echo ========================================
echo ISCIM - Sistema de Previsao Academica
echo Instalando dependencias...
echo ========================================
echo.

pip install -r requirements.txt

echo.
echo ========================================
echo Instalacao concluida!
echo.
echo Para treinar o modelo:
echo python treinar_rf.py
echo.
echo Para executar o app:
echo streamlit run app_rf.py
echo ========================================
pause