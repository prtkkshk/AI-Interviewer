# Starts the backend and frontend together for local development.
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")

$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"

if (-not (Test-Path (Join-Path $backend ".venv"))) {
    Write-Host "No virtualenv found. Run scripts\setup.ps1 first (or see README)." -ForegroundColor Red
    exit 1
}

Write-Host "Starting backend on http://localhost:8020 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "cd '$backend'; .\.venv\Scripts\Activate.ps1; uvicorn app.main:app --reload --port 8020"
)

Start-Sleep -Seconds 2

Write-Host "Starting frontend on http://localhost:5183 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command", "cd '$frontend'; npm run dev"
)

Write-Host "Both processes launched in separate windows. Open http://localhost:5183" -ForegroundColor Green
