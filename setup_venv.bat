@echo off
chcp 65001 >nul
echo ============================================
echo  THIET LAP MOI TRUONG AO (VIRTUAL ENVIRONMENT)
echo ============================================
echo.

REM Kiem tra Python
python --version 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Python! Hay cai dat Python 3.8+ tu python.org
    pause
    exit /b 1
)

echo [1/4] Tao virtual environment...
if not exist venv (
    python -m venv venv
    if errorlevel 1 (
        echo [LOI] Khong the tao venv. Thu: python -m venv venv --without-pip
        pause
        exit /b 1
    )
) else (
    echo [OK] venv da ton tai
)

echo [2/4] Kich hoat virtual environment...
call venv\Scripts\activate.bat

echo [3/4] Nang cap pip...
python -m pip install --upgrade pip

echo [4/4] Cai dat dependencies...
pip install -r requirements.txt

echo.
echo ============================================
echo  HOAN TAT! DE CHAY CHUONG TRINH:
echo ============================================
echo.
echo   venv\Scripts\activate
echo   python run_all.py
echo.
echo  HOAC CHAY TRUC TIEP (khong can activate lan nua):
echo   venv\Scripts\python.exe run_all.py
echo.
pause