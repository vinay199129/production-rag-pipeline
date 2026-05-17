# Windows PowerShell variant of scripts/reset_db.sh.
# Drops + recreates the rag database, then applies migrations.
[CmdletBinding()]
param()
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $scriptDir

# Load .env if present
$envFile = Join-Path $root ".env"
if (Test-Path $envFile) {
  Get-Content $envFile | ForEach-Object {
    if ($_ -match "^\s*#") { return }
    if ($_ -match "^\s*$") { return }
    $name, $value = $_ -split "=", 2
    if ($name -and $value) { Set-Item -Path "Env:$($name.Trim())" -Value $value.Trim() }
  }
}

if ($env:APP_ENV -eq "production") {
  Write-Error "Refusing to reset DB while APP_ENV=production"
}

$pgUser = if ($env:POSTGRES_USER) { $env:POSTGRES_USER } else { "rag" }
$pgDb   = if ($env:POSTGRES_DB)   { $env:POSTGRES_DB }   else { "rag" }

Write-Host "==> resetting DB $pgDb via docker compose exec"
$sql = @"
DROP DATABASE IF EXISTS $pgDb WITH (FORCE);
CREATE DATABASE $pgDb OWNER $pgUser;
"@
$sql | docker compose exec -T postgres psql -U $pgUser -d postgres -v ON_ERROR_STOP=1

Write-Host "==> applying migrations"
uv run rag-migrate up
