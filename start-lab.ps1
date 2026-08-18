# Single-server launcher: build UI if needed, run uvicorn, open browser.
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

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing backend\.venv. Create it: cd backend; python -m venv .venv; .\.venv\Scripts\activate; pip install -r requirements.txt"
}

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

Push-Location $Backend
try {
    if (Test-Path $VenvActivate) {
        . $VenvActivate
    }
    & $VenvPython -m uvicorn app.main:app --host $hostBind --port 8000
} finally {
    Pop-Location
}
