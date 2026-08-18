# LAN-only mode: bind 0.0.0.0 and print local IP. Not full internet access.
# Prefer .\start-lab-public.ps1 for a public HTTPS tunnel without opening router ports.
$ErrorActionPreference = "Stop"
& "$PSScriptRoot\start-lab.ps1" -Lan
exit $LASTEXITCODE
