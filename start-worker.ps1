# Start Study Job worker only (independent of API lifecycle).
# Usage: .\start-worker.ps1
# Stop: Ctrl+C in this window, or .\stop-lab.ps1
# P1: reuses a live matching worker instead of starting a second instance.

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Backend = Join-Path $Root "backend"
$VenvPython = Join-Path $Backend ".venv\Scripts\python.exe"
$VenvActivate = Join-Path $Backend ".venv\Scripts\Activate.ps1"
$DataDir = Join-Path $Backend "data"
$WorkerPidFile = Join-Path $DataDir "study_worker.pid"

. (Join-Path $Root "lab-process.ps1")

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing backend\.venv. Create it: cd backend; python -m venv .venv; .\.venv\Scripts\activate; pip install -r requirements.txt"
}

Write-Host "Running research dependency preflight..."
Push-Location $Backend
try {
    & $VenvPython -m app.services.research_preflight
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Preflight failed. Install missing packages then retry:" -ForegroundColor Yellow
        Write-Host "  $VenvPython -m pip install -r requirements.txt"
        Write-Error "Research dependencies missing (see above)."
    }
} finally {
    Pop-Location
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

$existing = Get-LiveStudyWorker $WorkerPidFile
if ($existing) {
    Write-Host "Live Study worker already running PID=$($existing.ProcessId) — not starting a second worker." -ForegroundColor Green
    Write-Host "Command: $($existing.CommandLine)"
    Write-Host "Full shutdown: .\stop-lab.ps1"
    exit 0
}

Write-Host "Starting Study Job worker (python -m app.workers.study_worker)..."
Push-Location $Backend
try {
    if (Test-Path $VenvActivate) { . $VenvActivate }
    # Foreground: Ctrl+C stops this worker only (API keeps running).
    $worker = Start-Process -FilePath $VenvPython `
        -ArgumentList @("-m", "app.workers.study_worker") `
        -WorkingDirectory $Backend -PassThru -NoNewWindow
    Set-Content -Path $WorkerPidFile -Value $worker.Id -Encoding ascii
    Write-Host "Worker PID=$($worker.Id) (written to backend\data\study_worker.pid)"
    Write-Host "API exit does NOT stop this worker. Full shutdown: .\stop-lab.ps1"
    Wait-Process -Id $worker.Id
} finally {
    if (Test-Path $WorkerPidFile) {
        $still = Get-LiveStudyWorker $WorkerPidFile
        if (-not $still) {
            Remove-Item $WorkerPidFile -Force -ErrorAction SilentlyContinue
        }
    }
    Pop-Location
}
