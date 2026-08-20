# Public HTTPS access via Cloudflare Quick Tunnel (preferred) or ngrok.
# Lab stays bound to 127.0.0.1; the tunnel forwards. Requires AILAB_ACCESS_PASSWORD
# (generated and printed if unset). Demo/lab only — stop the tunnel when finished.
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Backend = Join-Path $Root "backend"
$Frontend = Join-Path $Root "frontend"
$DistIndex = Join-Path $Frontend "dist\index.html"
$VenvPython = Join-Path $Backend ".venv\Scripts\python.exe"
$LogDir = Join-Path $env:TEMP "ailab-public"
$UvicornOut = Join-Path $LogDir "uvicorn.out.log"
$UvicornErr = Join-Path $LogDir "uvicorn.err.log"
$TunnelOut = Join-Path $LogDir "tunnel.out.log"
$TunnelErr = Join-Path $LogDir "tunnel.err.log"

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

function Find-CommandPath([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Get-PublicUrlFromText([string]$Text) {
    if (-not $Text) { return $null }
    $m = [regex]::Match($Text, 'https://[a-zA-Z0-9.-]+\.(trycloudflare\.com|ngrok-free\.app|ngrok\.io|ngrok\.app)[^\s\"'']*')
    if ($m.Success) { return $m.Value.TrimEnd('.', ',', ')', ']') }
    return $null
}

function Wait-ForPublicUrl([string[]]$LogPaths, [int]$TimeoutSec = 90) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        foreach ($path in $LogPaths) {
            if (-not (Test-Path $path)) { continue }
            try {
                $text = Get-Content -Path $path -Raw -ErrorAction SilentlyContinue
                $url = Get-PublicUrlFromText $text
                if ($url) { return $url }
            } catch {
                # file may be locked briefly
            }
        }
        # ngrok local API (if running)
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 2 -ErrorAction SilentlyContinue
            $https = $resp.tunnels | Where-Object { $_.public_url -like "https://*" } | Select-Object -First 1
            if ($https) { return $https.public_url }
        } catch {
            # ngrok API not up
        }
        Start-Sleep -Seconds 1
    }
    return $null
}

function Wait-ForHealth([int]$TimeoutSec = 60) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { return $true }
        } catch {
            # not ready
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Show-CloudflaredInstallHelp {
    Write-Host ""
    Write-Host "Neither cloudflared nor ngrok was found on PATH." -ForegroundColor Red
    Write-Host "Install Cloudflare Tunnel (recommended) then re-run this script:" -ForegroundColor Yellow
    Write-Host "  winget install --id Cloudflare.cloudflared"
    Write-Host "  choco install cloudflared"
    Write-Host "  Or download: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
    Write-Host ""
    Write-Host "Optional alternative: install ngrok (https://ngrok.com/download) and ensure 'ngrok' is on PATH."
    Write-Host "For LAN-only access (not internet), use: .\start-lab-lan.ps1"
    Write-Host ""
}

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing backend\.venv. Create it: cd backend; python -m venv .venv; .\.venv\Scripts\activate; pip install -r requirements.txt"
}

Write-Host "Running research dependency preflight..."
Push-Location $Backend
try {
    & $VenvPython -m app.services.research_preflight
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Preflight failed. Install: $VenvPython -m pip install -r requirements.txt" -ForegroundColor Yellow
        Write-Error "Research dependencies missing."
    }
} finally {
    Pop-Location
}

$cloudflared = Find-CommandPath "cloudflared"
$ngrok = Find-CommandPath "ngrok"
if (-not $cloudflared -and -not $ngrok) {
    Show-CloudflaredInstallHelp
    exit 1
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

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
foreach ($f in @($UvicornOut, $UvicornErr, $TunnelOut, $TunnelErr)) {
    if (Test-Path $f) { Remove-Item $f -Force -ErrorAction SilentlyContinue }
}

# Shared password required for public mode
$generatedPassword = $false
if (-not $env:AILAB_ACCESS_PASSWORD -or -not $env:AILAB_ACCESS_PASSWORD.Trim()) {
    $bytes = New-Object byte[] 18
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $env:AILAB_ACCESS_PASSWORD = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', 'x').Replace('/', 'y')
    $generatedPassword = $true
}

Write-Host ""
Write-Host "=== AI Image Processing Lab — PUBLIC MODE ===" -ForegroundColor Cyan
Write-Host "SECURITY (demo/lab only):"
Write-Host "  - Anyone with the HTTPS link can reach this machine's lab process."
Write-Host "  - Uploads and plugins run on YOUR PC. Do not share the link casually."
Write-Host "  - Stop this script (Ctrl+C) when finished to tear down the tunnel."
Write-Host ""
if ($generatedPassword) {
    Write-Host "Generated shared password (copy now; shown once):" -ForegroundColor Yellow
} else {
    Write-Host "Using AILAB_ACCESS_PASSWORD from environment:" -ForegroundColor Yellow
}
Write-Host "  $($env:AILAB_ACCESS_PASSWORD)" -ForegroundColor Green
Write-Host "Share this password with people who should unlock the UI."
Write-Host ""

$uvicorn = $null
$tunnel = $null
$worker = $null
$DataDir = Join-Path $Backend "data"
$WorkerPidFile = Join-Path $DataDir "study_worker.pid"
$ApiPidFile = Join-Path $DataDir "api.pid"
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
try {
    Write-Host "Starting Study Job worker (independent of API lifecycle)..."
    $worker = Start-Process -FilePath $VenvPython `
        -ArgumentList @("-m", "app.workers.study_worker") `
        -WorkingDirectory $Backend `
        -PassThru `
        -WindowStyle Minimized
    Set-Content -Path $WorkerPidFile -Value $worker.Id -Encoding ascii
    Write-Host "Worker PID=$($worker.Id) (survives API/tunnel exit; stop with .\stop-lab.ps1)"

    Write-Host "Starting uvicorn on 127.0.0.1:8000 (local only; tunnel will forward)..."
    $uvicornArgs = @(
        "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1",
        "--port", "8000"
    )
    $uvicorn = Start-Process -FilePath $VenvPython `
        -ArgumentList $uvicornArgs `
        -WorkingDirectory $Backend `
        -RedirectStandardOutput $UvicornOut `
        -RedirectStandardError $UvicornErr `
        -PassThru `
        -WindowStyle Hidden
    Set-Content -Path $ApiPidFile -Value $uvicorn.Id -Encoding ascii

    if (-not (Wait-ForHealth 60)) {
        Write-Host "uvicorn failed to become healthy. Logs:" -ForegroundColor Red
        if (Test-Path $UvicornErr) { Get-Content $UvicornErr }
        throw "Lab API did not start on http://127.0.0.1:8000/api/health"
    }
    Write-Host "Lab API is healthy on http://127.0.0.1:8000/"

    if ($cloudflared) {
        Write-Host "Starting Cloudflare Quick Tunnel via cloudflared..."
        $tunnel = Start-Process -FilePath $cloudflared `
            -ArgumentList @("tunnel", "--url", "http://127.0.0.1:8000") `
            -RedirectStandardOutput $TunnelOut `
            -RedirectStandardError $TunnelErr `
            -PassThru `
            -WindowStyle Hidden
    } else {
        Write-Host "cloudflared not found; starting ngrok http 8000..."
        $tunnel = Start-Process -FilePath $ngrok `
            -ArgumentList @("http", "8000") `
            -RedirectStandardOutput $TunnelOut `
            -RedirectStandardError $TunnelErr `
            -PassThru `
            -WindowStyle Hidden
    }

    Write-Host "Waiting for public HTTPS URL..."
    $publicUrl = Wait-ForPublicUrl @($TunnelOut, $TunnelErr) 90
    if (-not $publicUrl) {
        Write-Host "Could not detect public URL from tunnel logs." -ForegroundColor Red
        Write-Host "Tunnel stdout/stderr:" -ForegroundColor Yellow
        if (Test-Path $TunnelOut) { Get-Content $TunnelOut }
        if (Test-Path $TunnelErr) { Get-Content $TunnelErr }
        throw "Public tunnel URL not detected."
    }

    Write-Host ""
    Write-Host "Public HTTPS URL:" -ForegroundColor Green
    Write-Host "  $publicUrl" -ForegroundColor Green
    Write-Host "Password: $($env:AILAB_ACCESS_PASSWORD)"
    Write-Host ""
    Write-Host "Open the URL, enter the password in the unlock prompt, then use the lab."
    Write-Host "Press Ctrl+C to stop the API and tunnel (worker keeps running)."
    Write-Host "Full shutdown (API + worker): .\stop-lab.ps1"
    Write-Host ""

    try {
        Start-Process $publicUrl
    } catch {
        # ignore browser open failures
    }

    while ($true) {
        if ($uvicorn.HasExited) {
            Write-Host "uvicorn exited (code $($uvicorn.ExitCode))." -ForegroundColor Red
            break
        }
        if ($tunnel.HasExited) {
            Write-Host "Tunnel process exited (code $($tunnel.ExitCode))." -ForegroundColor Red
            break
        }
        Start-Sleep -Seconds 2
    }
}
finally {
    Write-Host "Shutting down API + tunnel (worker left running)..."
    foreach ($proc in @($tunnel, $uvicorn)) {
        if ($null -eq $proc) { continue }
        try {
            if (-not $proc.HasExited) {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            }
        } catch {
            # ignore
        }
    }
    if (Test-Path $ApiPidFile) { Remove-Item $ApiPidFile -Force -ErrorAction SilentlyContinue }
    # P0-5: do NOT stop Study worker on API/tunnel exit.
    if ($worker -and -not $worker.HasExited) {
        Write-Host "Study worker PID=$($worker.Id) still running (.\stop-lab.ps1 to stop)." -ForegroundColor Yellow
    }
    Write-Host "Tunnel link is no longer valid."
}
