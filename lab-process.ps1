# Shared helpers for start-lab / start-worker / stop-lab (single-worker P1).
# Dot-source from those scripts: . (Join-Path $PSScriptRoot "lab-process.ps1")

function Get-CimProcessById([int]$ProcId) {
    if ($ProcId -le 0) { return $null }
    return Get-CimInstance Win32_Process -Filter "ProcessId=$ProcId" -ErrorAction SilentlyContinue
}

function Test-CommandMatchesStudyWorker([string]$CommandLine) {
    if ([string]::IsNullOrWhiteSpace($CommandLine)) { return $false }
    return ($CommandLine -match 'app\.workers\.study_worker')
}

function Test-CommandMatchesLabApi([string]$CommandLine) {
    if ([string]::IsNullOrWhiteSpace($CommandLine)) { return $false }
    return ($CommandLine -match 'uvicorn' -and $CommandLine -match 'app\.main:app')
}

function Read-PidFile([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    $raw = (Get-Content -Path $Path -Raw -ErrorAction SilentlyContinue)
    if ($null -eq $raw) { return $null }
    $raw = $raw.Trim()
    $procId = 0
    if (-not [int]::TryParse($raw, [ref]$procId) -or $procId -le 0) {
        return $null
    }
    return $procId
}

function Get-LiveStudyWorker([string]$PidFile) {
    <#
    .SYNOPSIS
      Returns the live Win32_Process for study_worker if PID file points at a matching process.
      Removes stale PID files (dead PID or wrong command line).
    #>
    $procId = Read-PidFile $PidFile
    if ($null -eq $procId) {
        if (Test-Path $PidFile) {
            Write-Host "Removing invalid worker pid file: $PidFile"
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        }
        return $null
    }
    $proc = Get-CimProcessById $procId
    if (-not $proc) {
        Write-Host "Stale worker PID=$procId (process gone); removing $PidFile"
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        return $null
    }
    if (-not (Test-CommandMatchesStudyWorker $proc.CommandLine)) {
        Write-Host "PID=$procId is not study_worker (cmd=$($proc.CommandLine)); leaving process, removing stale pid file"
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        return $null
    }
    return $proc
}

function Stop-PidFileIfMatches {
    param(
        [string]$Path,
        [string]$Label,
        [ValidateSet("worker", "api")]
        [string]$Kind
    )
    if (-not (Test-Path $Path)) {
        Write-Host "${Label}: no pid file ($Path)"
        return
    }
    $procId = Read-PidFile $Path
    if ($null -eq $procId) {
        Write-Host "${Label}: invalid pid file contents; removing"
        Remove-Item $Path -Force -ErrorAction SilentlyContinue
        return
    }
    $proc = Get-CimProcessById $procId
    if (-not $proc) {
        Write-Host "$Label PID=$procId already exited"
        Remove-Item $Path -Force -ErrorAction SilentlyContinue
        return
    }
    $matches = $false
    if ($Kind -eq "worker") {
        $matches = Test-CommandMatchesStudyWorker $proc.CommandLine
    } else {
        $matches = Test-CommandMatchesLabApi $proc.CommandLine
    }
    if (-not $matches) {
        Write-Host "${Label}: PID=$procId command line does not match lab $Kind; not killing. Removing stale pid file."
        Write-Host "  cmd=$($proc.CommandLine)"
        Remove-Item $Path -Force -ErrorAction SilentlyContinue
        return
    }
    try {
        Write-Host "Stopping $Label PID=$procId ..."
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 300
    } catch {
        Write-Host "${Label}: stop failed: $_"
    }
    Remove-Item $Path -Force -ErrorAction SilentlyContinue
}
