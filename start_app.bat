@echo off
REM Script de lancement de l'interface Streamlit XAI
REM Usage: Double-cliquer sur ce fichier ou executer "start_app.bat" dans le terminal

echo ========================================
echo   Interface Streamlit XAI
echo   Projet Explainable AI
echo ========================================
echo.

REM Verifier que l'environnement virtuel existe
if not exist "venv\Scripts\streamlit.exe" (
    echo ERREUR: Environnement virtuel non trouve!
    echo Veuillez d'abord executer:
    echo   python -m venv venv
    echo   .\venv\Scripts\Activate.ps1
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)

echo Lancement de l'application Streamlit...
echo L'interface s'ouvrira dans votre navigateur.
echo.
echo Appuyez sur Ctrl+C pour arreter l'application.
echo ========================================
echo.

REM Lancer Streamlit avec l'environnement virtuel
.\venv\Scripts\streamlit.exe run app.py

pause
