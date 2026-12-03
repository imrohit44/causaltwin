param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project environment not found. Create it and install dependencies with: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e '.[dev]'"
}

Push-Location (Join-Path $repositoryRoot "frontend")
try {
    npm run build
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend build failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

Write-Host "Starting CausalTwin at http://$HostAddress`:$Port"
Write-Host "Press Ctrl+C to stop."
& $python -m uvicorn api.server:app --host $HostAddress --port $Port
