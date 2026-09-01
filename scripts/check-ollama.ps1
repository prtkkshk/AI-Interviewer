# Verifies Ollama is running, the configured model is pulled, and measures this machine's
# actual per-token latency. Run this before reporting a "hang" - on CPU it may just be slow.
$ErrorActionPreference = "Stop"

$envFile = Join-Path $PSScriptRoot "..\backend\.env"
$model = "qwen2.5:3b-instruct-q4_K_M"
$baseUrl = "http://localhost:11434"

if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^AIC_MODEL_NAME=(.+)$')      { $model   = $Matches[1].Trim() }
        if ($_ -match '^AIC_OLLAMA_BASE_URL=(.+)$') { $baseUrl = $Matches[1].Trim() }
    }
}

Write-Host "Checking Ollama at $baseUrl ..." -ForegroundColor Cyan
try {
    $tags = Invoke-RestMethod -Uri "$baseUrl/api/tags" -TimeoutSec 10
} catch {
    Write-Host "FAIL: Ollama is not reachable. Start the Ollama app, then retry." -ForegroundColor Red
    exit 1
}

$available = $tags.models | ForEach-Object { $_.name }
Write-Host "Models present: $($available -join ', ')"

if ($available -notcontains $model) {
    Write-Host "FAIL: model '$model' is not pulled." -ForegroundColor Red
    Write-Host "  Run: ollama pull $model" -ForegroundColor Yellow
    Write-Host "  (If that tag does not exist, pull the closest one and set AIC_MODEL_NAME in backend\.env)"
    exit 1
}

Write-Host "Measuring latency (one short generation) ..." -ForegroundColor Cyan
$body = @{ model = $model; prompt = "Reply with one word: ready"; stream = $false } | ConvertTo-Json
$sw = [Diagnostics.Stopwatch]::StartNew()
$null = Invoke-RestMethod -Uri "$baseUrl/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300
$sw.Stop()

Write-Host ("OK: {0} responded in {1:N1}s" -f $model, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
if ($sw.Elapsed.TotalSeconds -gt 20) {
    Write-Host "Note: this machine is slow for this model. Interview turns will take a while - that is expected on CPU." -ForegroundColor Yellow
}
