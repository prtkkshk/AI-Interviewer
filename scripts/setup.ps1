# scripts\setup.ps1 — First-run setup for AI Interview Coach
# Usage: pwsh scripts\setup.ps1 (or powershell -ExecutionPolicy Bypass -File scripts\setup.ps1)
$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  AI Interview Coach -- One-Command Setup" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# 1. Check Python
Write-Host "`n[1/6] Checking Python..." -ForegroundColor Cyan
try {
    $pyVer = & python --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: Python command returned non-zero exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "Found: $pyVer" -ForegroundColor Green
    if ($pyVer -notmatch '^Python 3\.(1[1-9]|[2-9][0-9])') {
        Write-Host "WARNING: Python 3.11+ is recommended. Found: $pyVer" -ForegroundColor Yellow
    }
} catch {
    Write-Host "FAIL: Python is not found on PATH. Install Python 3.11+ from python.org with 'Add to PATH' checked." -ForegroundColor Red
    exit 1
}

# 2. Check Node
Write-Host "`n[2/6] Checking Node.js..." -ForegroundColor Cyan
try {
    $nodeVer = & node --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: Node command returned non-zero exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "Found: $nodeVer" -ForegroundColor Green
} catch {
    Write-Host "FAIL: Node.js is not found on PATH. Install Node 20+ LTS from nodejs.org." -ForegroundColor Red
    exit 1
}

# 3. Backend virtual environment & dependencies
Write-Host "`n[3/6] Setting up backend environment..." -ForegroundColor Cyan
$venvPath = Join-Path $backend ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "Creating virtualenv at backend\.venv ..." -ForegroundColor Yellow
    & python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: Failed to create virtualenv at backend\.venv (exit code $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

$venvPip = Join-Path $venvPath "Scripts\pip.exe"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$venvAlembic = Join-Path $venvPath "Scripts\alembic.exe"

if (-not (Test-Path $venvPip)) {
    Write-Host "FAIL: Virtualenv pip executable not found at $venvPip." -ForegroundColor Red
    exit 1
}

Write-Host "Installing backend dependencies (pip install -e '.[dev]')..." -ForegroundColor Yellow
Push-Location $backend
try {
    & $venvPip install -e ".[dev]" --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: pip install failed with exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

$envFile = Join-Path $backend ".env"
$envExample = Join-Path $backend ".env.example"
if (-not (Test-Path $envFile) -and (Test-Path $envExample)) {
    Write-Host "Creating backend\.env from .env.example ..." -ForegroundColor Yellow
    Copy-Item $envExample $envFile
}

# 4. Frontend dependencies
Write-Host "`n[4/6] Installing frontend dependencies (npm install)..." -ForegroundColor Cyan
Push-Location $frontend
try {
    & npm install --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: npm install failed with exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

# 5. Database migrations and seeding
Write-Host "`n[5/6] Running database migrations and seeding content..." -ForegroundColor Cyan
Push-Location $backend
try {
    if (-not (Test-Path $venvAlembic)) {
        Write-Host "FAIL: Alembic executable not found at $venvAlembic." -ForegroundColor Red
        exit 1
    }
    & $venvAlembic upgrade head
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: alembic upgrade head failed with exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    
    $seedScript = Join-Path $backend "scripts\seed_content.py"
    & $venvPython $seedScript
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: Database seeding script failed with exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

# 6. Check Ollama and Model
Write-Host "`n[6/6] Checking Ollama service and model..." -ForegroundColor Cyan
$checkScript = Join-Path $PSScriptRoot "check-ollama.ps1"
if (-not (Test-Path $checkScript)) {
    Write-Host "FAIL: check-ollama.ps1 not found at $checkScript." -ForegroundColor Red
    exit 1
}

$psExe = if (Get-Command pwsh -ErrorAction SilentlyContinue) { "pwsh" } else { "powershell" }
& $psExe -ExecutionPolicy Bypass -File $checkScript
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: Ollama check failed with exit code $LASTEXITCODE." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "`n==================================================" -ForegroundColor Green
Write-Host "  Setup complete! To run the application:" -ForegroundColor Green
Write-Host "    pwsh scripts\run-dev.ps1" -ForegroundColor Yellow
Write-Host "  Then open: http://localhost:5183" -ForegroundColor Yellow
Write-Host "==================================================" -ForegroundColor Green
