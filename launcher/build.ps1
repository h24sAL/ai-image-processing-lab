# Build Start-Lab.exe into the lab root (parent of this folder).
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
$Root = Split-Path $Here -Parent
$Source = Join-Path $Here "StartLab.cs"
$OutExe = Join-Path $Root "Start-Lab.exe"

$candidates = @(
    (Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
    (Join-Path $env:WINDIR "Microsoft.NET\Framework\v4.0.30319\csc.exe")
)
$csc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $csc) {
    Write-Error "csc.exe (.NET Framework 4) not found."
}

Write-Host "Compiling with: $csc"
& $csc /nologo /optimize+ /target:exe /out:$OutExe $Source
if ($LASTEXITCODE -ne 0) {
    Write-Error "Compile failed (exit $LASTEXITCODE)."
}

Write-Host "Built: $OutExe"
Get-Item $OutExe | Format-List FullName, Length, LastWriteTime
