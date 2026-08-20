# Single-server launcher: build UI if needed, start worker + API.
# API exit does NOT kill the Study worker (P0-5). Use .\stop-lab.ps1 for full shutdown.
# Optional: -Lan binds 0.0.0.0 and prints LAN IP (same Wi-Fi / LAN only — not internet).
param(
    [switch]$Lan
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Backend = Join-Path $Root "backend"
$Frontend = Join-Path $Root "frontend"
$DistIndex = Join-Path $Frontend "dist\index.html"
$VenvPython = Join-Path $Backend ".venv\Scripts\python.exe"
$VenvActivate = Join-Path $Backend ".venv\Scripts\Activate.ps1"
$DataDir = Join-Path $Backend "data"
$WorkerPidFile = Join-Path $DataDir "study_worker.pid"
$ApiPidFile = Join-Path $DataDir "api.pid"

. (Join-Path $Root "lab-process.ps1")

function Test-FrontendNeedsBuild {
    if (-not (Test-Path $DistIndex)) { return $true }
    $distTime = (Get-Item $DistIndex).LastWriteTimeUtc
    $srcDirs = @(
        (Join-Path $Frontend "src"),
        (Join-Path $Frontend "index.html"),
        (Join-Path $Frontend "package.json"),
        (Join-Path $Frontend "vite.config.ts"),
        (Join-Path $Frontend ".env.production")
    )
    foreach ($path in $srcDirs) {
        if (-not (Test-Path $path)) { continue }
        $item = Get-Item $path
        if ($item.PSIsContainer) {
            $newest = Get-ChildItem $path -Recurse -File -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTimeUtc -Descending |
                Select-Object -First 1
            if ($newest -and $newest.LastWriteTimeUtc -gt $distTime) { return $true }
        } elseif ($item.LastWriteTimeUtc -gt $distTime) {
            return $true
        }
    }
    return $false
}

function Get-LanIPv4 {
    $candidates = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.PrefixOrigin -ne "WellKnown" -and
            $_.AddressState -eq "Preferred"
        } |
        Sort-Object InterfaceMetric
    if ($candidates) { return $candidates[0].IPAddress }
    return $null
}

function Invoke-ResearchPreflight {
    Write-Host "Running research dependency preflight..."
    Push-Location $Backend
    try {
        & $VenvPython -m app.services.research_preflight
        if ($LASTEXITCODE -ne 0) {
            Write-Host ""
            Write-Host "Preflight failed. Missing research packages (e.g. pycocotools)." -ForegroundColor Yellow
            Write-Host "Install then re-run:" -ForegroundColor Yellow
            Write-Host "  $VenvPython -m pip install -r requirements.txt"
            Write-Host "  # or: $VenvPython -m pip install -r requirements-research.txt"
            Write-Error "Research dependencies missing (see preflight output above)."
        }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing backend\.venv. Create it: cd backend; python -m venv .venv; .\.venv\Scripts\activate; pip install -r requirements.txt"
}

Invoke-ResearchPreflight

if (Test-FrontendNeedsBuild) {
    Write-Host "Building frontend (dist missing or stale)..."
    Push-Location $Frontend
    try {
        if (-not (Test-Path (Join-Path $Frontend "node_modules"))) {
            npm install
        }
        npm run build
    } finally {
        Pop-Location
    }
    if (-not (Test-Path $DistIndex)) {
        Write-Error "frontend\dist\index.html missing after build."
    }
} else {
    Write-Host "Using existing frontend\dist"
}

$hostBind = "127.0.0.1"
if ($Lan) {
    $hostBind = "0.0.0.0"
    $lanIp = Get-LanIPv4
    Write-Host ""
    Write-Host "LAN mode: binding $hostBind:8000 (reachable on your local network)." -ForegroundColor Yellow
    Write-Host "  This is NOT full internet access. Prefer .\start-lab-public.ps1 for a public HTTPS tunnel." -ForegroundColor Yellow
    if ($lanIp) {
        Write-Host "  Open on this PC:  http://127.0.0.1:8000/"
        Write-Host "  Open on LAN:      http://${lanIp}:8000/"
        Start-Process "http://127.0.0.1:8000/"
    } else {
        Write-Host "  Could not detect LAN IPv4; try http://127.0.0.1:8000/ locally."
        Start-Process "http://127.0.0.1:8000/"
    }
    Write-Host ""
} else {
    Write-Host "Starting AI Image Processing Lab at http://127.0.0.1:8000/"
    Start-Process "http://127.0.0.1:8000/"
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

Push-Location $Backend
try {
    if (Test-Path $VenvActivate) {
        . $VenvActivate
    }
    $existingWorker = Get-LiveStudyWorker $WorkerPidFile
    $worker = $null
    if ($existingWorker) {
        Write-Host "Reusing live Study worker PID=$($existingWorker.ProcessId) (single-worker; not starting a second)." -ForegroundColor Green
    } else {
        Write-Host "Starting Study Job worker (python -m app.workers.study_worker)..."
        $worker = Start-Process -FilePath $VenvPython -ArgumentList @("-m", "app.workers.study_worker") `
            -WorkingDirectory $Backend -PassThru -WindowStyle Minimized
        Set-Content -Path $WorkerPidFile -Value $worker.Id -Encoding ascii
        Write-Host "Worker PID=$($worker.Id) written to backend\data\study_worker.pid (survives API exit)"
    }
    Write-Host "Stop worker: .\stop-lab.ps1  OR  Ctrl+C on a .\start-worker.ps1 window"
    Write-Host "Starting API (uvicorn). Closing/stopping API will NOT kill the worker."
    try {
        $api = Start-Process -FilePath $VenvPython `
            -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", $hostBind, "--port", "8000") `
            -WorkingDirectory $Backend -PassThru -NoNewWindow
        Set-Content -Path $ApiPidFile -Value $api.Id -Encoding ascii
        Wait-Process -Id $api.Id
    } finally {
        if (Test-Path $ApiPidFile) { Remove-Item $ApiPidFile -Force -ErrorAction SilentlyContinue }
        # P0-5: do NOT Stop-Process the worker here — jobs must survive API restart.
        if ($worker -and -not $worker.HasExited) {
            Write-Host "API stopped; Study worker PID=$($worker.Id) still running (use .\stop-lab.ps1 to stop)." -ForegroundColor Yellow
        } elseif ($existingWorker) {
            Write-Host "API stopped; Study worker PID=$($existingWorker.ProcessId) still running (use .\stop-lab.ps1 to stop)." -ForegroundColor Yellow
        }
    }
} finally {
    Pop-Location
}
