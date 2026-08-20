# Start API only (uvicorn). Does not manage the Study worker.
# Prefer .\start-lab.ps1 to start both; use .\start-worker.ps1 separately for durable jobs.
param(
    [string]$HostBind = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Backend = Join-Path $Root "backend"
$VenvPython = Join-Path $Backend ".venv\Scripts\python.exe"
$VenvActivate = Join-Path $Backend ".venv\Scripts\Activate.ps1"
$DataDir = Join-Path $Backend "data"
$ApiPidFile = Join-Path $DataDir "api.pid"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing backend\.venv. Create it: cd backend; python -m venv .venv; .\.venv\Scripts\activate; pip install -r requirements.txt"
}

# Research dependency preflight (P0-2)
Write-Host "Running research dependency preflight..."
Push-Location $Backend
try {
    & $VenvPython -m app.services.research_preflight
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Preflight failed. Install missing packages then retry:" -ForegroundColor Yellow
        Write-Host "  $VenvPython -m pip install -r requirements.txt"
        Write-Host "  (or requirements-research.txt for research extras)"
        Write-Error "Research dependencies missing (see above)."
    }
} finally {
    Pop-Location
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
Write-Host "Starting API (uvicorn) on ${HostBind}:${Port} ..."
Push-Location $Backend
try {
    if (Test-Path $VenvActivate) { . $VenvActivate }
    $api = Start-Process -FilePath $VenvPython `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", $HostBind, "--port", "$Port") `
        -WorkingDirectory $Backend -PassThru -NoNewWindow
    Set-Content -Path $ApiPidFile -Value $api.Id -Encoding ascii
    Write-Host "API PID=$($api.Id) (written to backend\data\api.pid)"
    Write-Host "Worker is independent — start with .\start-worker.ps1; stop both with .\stop-lab.ps1"
    Wait-Process -Id $api.Id
} finally {
    if (Test-Path $ApiPidFile) { Remove-Item $ApiPidFile -Force -ErrorAction SilentlyContinue }
    Pop-Location
}
