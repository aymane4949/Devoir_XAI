# Script de lancement de l'interface Streamlit XAI
# Usage: .\start_app.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Interface Streamlit XAI" -ForegroundColor Green
Write-Host "  Projet Explainable AI" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Vérifier que l'environnement virtuel existe
if (-Not (Test-Path "venv\Scripts\streamlit.exe")) {
    Write-Host "ERREUR: Environnement virtuel non trouvé!" -ForegroundColor Red
    Write-Host "Veuillez d'abord exécuter:" -ForegroundColor Yellow
    Write-Host "  python -m venv venv" -ForegroundColor Yellow
    Write-Host "  .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
    Write-Host "  pip install -r requirements.txt" -ForegroundColor Yellow
    Read-Host "Appuyez sur Entrée pour quitter"
    exit 1
}

Write-Host "Lancement de l'application Streamlit..." -ForegroundColor Green
Write-Host "L'interface s'ouvrira dans votre navigateur." -ForegroundColor Yellow
Write-Host ""
Write-Host "Appuyez sur Ctrl+C pour arrêter l'application." -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Lancer Streamlit avec l'environnement virtuel
& .\venv\Scripts\streamlit.exe run app.py
