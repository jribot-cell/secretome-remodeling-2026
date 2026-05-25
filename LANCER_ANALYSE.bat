@echo off
echo ============================================================
echo  RIBOT 2026 - Secretome Remodeling Analysis Pipeline
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERREUR: Python non trouve!
    echo Installe Python depuis https://www.python.org/downloads/
    echo IMPORTANT: Coche "Add Python to PATH" pendant l'installation
    pause
    exit /b
)

echo [1/3] Installation des dependances...
pip install numpy scipy pandas matplotlib seaborn scikit-learn --quiet
if %errorlevel% neq 0 (
    echo ERREUR: Installation des packages echouee
    pause
    exit /b
)

echo [2/3] Lancement de l'analyse...
echo     Cela peut prendre quelques minutes (telechargement des donnees GEO)
echo.
python analysis_pipeline.py

echo.
echo [3/3] Termine!
echo     Resultats dans: results\tables\ et results\figures\
echo.
pause
