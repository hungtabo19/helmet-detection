# PowerShell script to setup virtual environment
# Run: PowerShell -ExecutionPolicy Bypass -File setup_venv.ps1

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  THIET LAP MOI TRUONG AO (VIRTUAL ENVIRONMENT)" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
try {
    $pyVersion = python --version 2>&1
    Write-Host "[OK] Python: $pyVersion" -ForegroundColor Green
} catch {
    Write-Host "[LOI] Khong tim thay Python! Cai dat tu python.org" -ForegroundColor Red
    Read-Host "Nhan Enter de thoat"
    exit 1
}

Write-Host "`n[1/4] Tao virtual environment..." -ForegroundColor Yellow
if (-not (Test-Path "venv")) {
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[LOI] Khong the tao venv" -ForegroundColor Red
        Read-Host "Nhan Enter de thoat"
        exit 1
    }
    Write-Host "[OK] Da tao venv" -ForegroundColor Green
} else {
    Write-Host "[OK] venv da ton tai" -ForegroundColor Green
}

Write-Host "`n[2/4] Kich hoat virtual environment..." -ForegroundColor Yellow
& venv\Scripts\Activate.ps1

Write-Host "`n[3/4] Nang cap pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

Write-Host "`n[4/4] Cai dat dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "  HOAN TAT!" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "DE CHAY CHUONG TRINH:" -ForegroundColor Yellow
Write-Host "  Option 1: ./venv/Scripts/Activate.ps1  ;  python run_all.py" -ForegroundColor White
Write-Host "  Option 2: ./venv/Scripts/python.exe run_all.py" -ForegroundColor White
Write-Host ""
Write-Host "NEU GAP LOI EXECUTION POLICY:" -ForegroundColor Yellow
Write-Host "  PowerShell -ExecutionPolicy Bypass -File setup_venv.ps1" -ForegroundColor White
Write-Host ""
Read-Host "Nhan Enter de thoat"