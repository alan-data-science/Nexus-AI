param(
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$frontendRoot = Join-Path $projectRoot 'frontend'
$dashboardUrl = 'http://127.0.0.1:5173'
$apiHealthUrl = 'http://127.0.0.1:8000/api/health'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "The project .venv interpreter was not found: $python"
}
if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'node_modules') -PathType Container)) {
    throw "Frontend dependencies are missing. Open a terminal in '$frontendRoot' and run 'npm ci' once."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw 'npm was not found. Install Node.js, then run this launcher again.'
}

function Test-NexusApi {
    try {
        $health = Invoke-RestMethod -Uri $apiHealthUrl -TimeoutSec 2
        return $health.status -eq 'ok' -and $health.database -eq 'connected'
    }
    catch {
        return $false
    }
}

function Test-NexusDashboard {
    try {
        $response = Invoke-WebRequest -Uri $dashboardUrl -TimeoutSec 2 -UseBasicParsing
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

if (Test-NexusApi) {
    Write-Host 'NEXUS API is already running.'
}
else {
    Start-Process `
        -FilePath $python `
        -ArgumentList '-m uvicorn backend.app:app --host 127.0.0.1 --port 8000' `
        -WorkingDirectory $projectRoot `
        -WindowStyle Minimized
    Write-Host 'Starting the local NEXUS API...'
}

if (Test-NexusDashboard) {
    Write-Host 'NEXUS dashboard is already running.'
}
else {
    Start-Process `
        -FilePath $env:ComSpec `
        -ArgumentList '/c npm run dev -- --host 127.0.0.1' `
        -WorkingDirectory $frontendRoot `
        -WindowStyle Minimized
    Write-Host 'Starting the local NEXUS dashboard...'
}

$apiReady = $false
$dashboardReady = $false
for ($attempt = 0; $attempt -lt 60; $attempt += 1) {
    $apiReady = Test-NexusApi
    $dashboardReady = Test-NexusDashboard
    if ($apiReady -and $dashboardReady) {
        break
    }
    Start-Sleep -Seconds 1
}

if (-not $apiReady) {
    throw 'The NEXUS API did not become ready. Check the minimized API console for errors.'
}
if (-not $dashboardReady) {
    throw 'The NEXUS dashboard did not become ready. Check the minimized frontend console for errors.'
}

if (-not $NoBrowser) {
    Start-Process $dashboardUrl
}
Write-Host "NEXUS AI is ready at $dashboardUrl"
Write-Host 'To stop it, close the minimized API and frontend console windows.'
