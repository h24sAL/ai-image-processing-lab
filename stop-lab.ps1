# Full lab shutdown: stop API and Study worker using PID files.
# Usage: .\stop-lab.ps1
# Does not rely on API exit to kill the worker (P0-5 lifecycle separation).
# Only Stop-Process when command line matches this lab's uvicorn / study_worker.

$ErrorActionPreference = "Continue"
$Root = $PSScriptRoot
$Backend = Join-Path $Root "backend"
$DataDir = Join-Path $Backend "data"
$ApiPidFile = Join-Path $DataDir "api.pid"
$WorkerPidFile = Join-Path $DataDir "study_worker.pid"

. (Join-Path $Root "lab-process.ps1")

Write-Host "Stopping AI Image Processing Lab (API + worker)..."
Stop-PidFileIfMatches -Path $ApiPidFile -Label "API" -Kind api
Stop-PidFileIfMatches -Path $WorkerPidFile -Label "Study worker" -Kind worker
Write-Host "Done. Start again with .\start-lab.ps1 (or .\start-api.ps1 + .\start-worker.ps1)."
