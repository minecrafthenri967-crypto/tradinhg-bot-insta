@echo off
REM Doppelklick zum Starten. Beim ersten Mal dauert es 1-2 Minuten (Installation).
cd /d "%~dp0"

if not exist venv\installiert.txt (
    echo Erstelle Python-Umgebung ...
    if not exist venv python -m venv venv || goto fehler
    venv\Scripts\python -m pip install --upgrade pip
    venv\Scripts\python -m pip install -r requirements.txt || goto fehler
    echo ok> venv\installiert.txt
)

echo Starte Beamer-Tastatur ...
venv\Scripts\python beamer_tastatur.py || goto fehler
exit /b 0

:fehler
echo.
echo ===== FEHLER - bitte den Text oben kopieren und an Claude schicken =====
python --version
pause
