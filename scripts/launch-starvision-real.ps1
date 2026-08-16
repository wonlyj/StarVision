[CmdletBinding()]
param(
    [string]$PythonExe,
    [int]$ApiPort = 8000,
    [int]$FrontendPort = 5173,
    [string]$RuntimeDataPath,
    [switch]$ValidateOnly,
    [switch]$SmokeTest
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$frontendRoot = Join-Path $projectRoot 'frontend'
$apiUrl = "http://127.0.0.1:$ApiPort"
$frontendUrl = "http://127.0.0.1:$FrontendPort"
$removeSmokeRuntime = $false

function Stop-WithMessage {
    param([Parameter(Mandatory)][string]$Message)

    Write-Host "ERROR: $Message" -ForegroundColor Red
    if (-not $ValidateOnly -and -not $SmokeTest) {
        Read-Host 'Press Enter to close'
    }
    exit 1
}

function Resolve-PythonExecutable {
    if ($PythonExe) {
        $candidate = $PythonExe
    }
    else {
        $projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $projectPython) {
            $candidate = $projectPython
        }
        elseif ($env:STARVISION_PYTHON) {
            $candidate = $env:STARVISION_PYTHON
        }
        else {
            $candidate = 'python'
        }
    }

    if (Test-Path -LiteralPath $candidate) {
        return (Resolve-Path -LiteralPath $candidate).Path
    }

    $command = Get-Command $candidate -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }

    Stop-WithMessage "Python was not found: $candidate. Activate the project environment, create .venv, or set STARVISION_PYTHON."
}

function Test-TcpPortInUse {
    param([Parameter(Mandatory)][int]$Port)

    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $connection = $client.ConnectAsync('127.0.0.1', $Port)
        return $connection.Wait(300) -and $client.Connected
    }
    catch {
        return $false
    }
    finally {
        $client.Dispose()
    }
}

function Wait-ForHttpStatus {
    param(
        [Parameter(Mandatory)][string]$Uri,
        [Parameter(Mandatory)][int]$TimeoutSeconds
    )

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Uri -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                return $true
            }
        }
        catch {
            # The service may still be starting. Retry until the deadline.
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Stop-ProcessTree {
    param([System.Diagnostics.Process]$Process)

    if ($Process -and -not $Process.HasExited) {
        & taskkill.exe /PID $Process.Id /T /F 2>$null | Out-Null
    }
}

if ($ApiPort -lt 1 -or $ApiPort -gt 65535 -or $FrontendPort -lt 1 -or $FrontendPort -gt 65535) {
    Stop-WithMessage 'API and frontend ports must be between 1 and 65535.'
}
if ($ApiPort -eq $FrontendPort) {
    Stop-WithMessage 'API and frontend ports must be different.'
}

if (-not $RuntimeDataPath) {
    if ($SmokeTest) {
        $RuntimeDataPath = ".tmp/launcher-smoke-$PID"
        $removeSmokeRuntime = $true
    }
    else {
        $RuntimeDataPath = 'backend/runtime-data'
    }
}
if ([System.IO.Path]::IsPathRooted($RuntimeDataPath)) {
    Stop-WithMessage 'RuntimeDataPath must be relative to the repository root.'
}

$runtimeData = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $RuntimeDataPath))
$projectPrefix = [System.IO.Path]::GetFullPath($projectRoot).TrimEnd('\') + '\'
if (-not $runtimeData.StartsWith($projectPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    Stop-WithMessage 'RuntimeDataPath must stay inside the repository root.'
}

$requiredPaths = @(
    'backend\api\main.py',
    'backend\worker\main.py',
    'configs\default.yaml',
    'frontend\package.json',
    'frontend\package-lock.json',
    'frontend\.env.example'
)

foreach ($relativePath in $requiredPaths) {
    $resolved = Join-Path $projectRoot $relativePath
    if (-not (Test-Path -LiteralPath $resolved)) {
        Stop-WithMessage "Required project file is missing: $relativePath"
    }
}

$resolvedPython = Resolve-PythonExecutable
$npmCommand = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npmCommand) {
    Stop-WithMessage 'npm.cmd was not found. Install Node.js LTS first.'
}

& $resolvedPython --version
if ($LASTEXITCODE -ne 0) {
    Stop-WithMessage 'The selected Python executable cannot run.'
}

& $resolvedPython -c 'import uvicorn; import backend.api.main; import backend.worker.main'
if ($LASTEXITCODE -ne 0) {
    Stop-WithMessage 'The selected Python environment is missing StarVision backend dependencies.'
}

& $npmCommand.Source --version
if ($LASTEXITCODE -ne 0) {
    Stop-WithMessage 'npm.cmd cannot run.'
}

if ($ValidateOnly) {
    Write-Host "Project root: $projectRoot"
    Write-Host "Python: $resolvedPython"
    Write-Host "npm: $($npmCommand.Source)"
    Write-Host "API: $apiUrl"
    Write-Host "Frontend: $frontendUrl"
    Write-Host "Runtime data: $RuntimeDataPath"
    Write-Host 'Validation completed successfully.' -ForegroundColor Green
    exit 0
}

if (Test-TcpPortInUse -Port $ApiPort) {
    Stop-WithMessage "API port $ApiPort is already in use. Stop the existing service or choose -ApiPort."
}
if (Test-TcpPortInUse -Port $FrontendPort) {
    Stop-WithMessage "Frontend port $FrontendPort is already in use. Stop the existing service or choose -FrontendPort."
}

if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'node_modules'))) {
    Write-Host 'Installing frontend dependencies from package-lock.json...'
    & $npmCommand.Source --prefix $frontendRoot ci
    if ($LASTEXITCODE -ne 0) {
        Stop-WithMessage 'Frontend dependency installation failed.'
    }
}

$envExample = Join-Path $frontendRoot '.env.example'
$envLocal = Join-Path $frontendRoot '.env.local'
if (-not $SmokeTest -and -not (Test-Path -LiteralPath $envLocal)) {
    Copy-Item -LiteralPath $envExample -Destination $envLocal
}

New-Item -ItemType Directory -Path $runtimeData -Force | Out-Null

$codeIdentity = (& git -C $projectRoot rev-parse --short HEAD 2>$null)
if (-not $codeIdentity) {
    $codeIdentity = 'local'
}

if ($SmokeTest) {
    $apiProcess = $null
    $workerProcess = $null
    $frontendProcess = $null
    $previousDataRoot = $env:STARVISION_BACKEND_DATA_ROOT
    $previousOrigins = $env:STARVISION_BACKEND_ALLOWED_ORIGINS
    $previousCodeIdentity = $env:STARVISION_CODE_IDENTITY
    $previousProxyTarget = $env:VITE_API_PROXY_TARGET

    try {
        $env:STARVISION_BACKEND_DATA_ROOT = $RuntimeDataPath
        $env:STARVISION_BACKEND_ALLOWED_ORIGINS = $frontendUrl
        $apiProcess = Start-Process -FilePath $resolvedPython -WorkingDirectory $projectRoot -ArgumentList @('-m', 'uvicorn', 'backend.api.main:app', '--host', '127.0.0.1', '--port', "$ApiPort") -WindowStyle Hidden -PassThru

        $env:STARVISION_CODE_IDENTITY = $codeIdentity
        $workerProcess = Start-Process -FilePath $resolvedPython -WorkingDirectory $projectRoot -ArgumentList @('-m', 'backend.worker.main', '--mode', 'real', '--config', 'configs/default.yaml') -WindowStyle Hidden -PassThru

        $env:VITE_API_PROXY_TARGET = $apiUrl
        $frontendProcess = Start-Process -FilePath $npmCommand.Source -WorkingDirectory $frontendRoot -ArgumentList @('run', 'dev', '--', '--host', '127.0.0.1', '--port', "$FrontendPort", '--strictPort') -WindowStyle Hidden -PassThru

        $frontendReady = Wait-ForHttpStatus -Uri "$frontendUrl/" -TimeoutSeconds 30
        $apiReady = Wait-ForHttpStatus -Uri "$apiUrl/api/v1/health/live" -TimeoutSeconds 30
        $workerReady = Wait-ForHttpStatus -Uri "$apiUrl/api/v1/health/ready" -TimeoutSeconds 30
        if (-not $frontendReady -or -not $apiReady -or -not $workerReady) {
            throw "Smoke test failed. frontend=$frontendReady api=$apiReady worker=$workerReady"
        }

        Write-Host "Smoke test passed: $frontendUrl, $apiUrl, Real Worker ready." -ForegroundColor Green
    }
    finally {
        Stop-ProcessTree -Process $frontendProcess
        Stop-ProcessTree -Process $workerProcess
        Stop-ProcessTree -Process $apiProcess
        $env:STARVISION_BACKEND_DATA_ROOT = $previousDataRoot
        $env:STARVISION_BACKEND_ALLOWED_ORIGINS = $previousOrigins
        $env:STARVISION_CODE_IDENTITY = $previousCodeIdentity
        $env:VITE_API_PROXY_TARGET = $previousProxyTarget
        if ($removeSmokeRuntime -and (Test-Path -LiteralPath $runtimeData)) {
            Remove-Item -LiteralPath $runtimeData -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    exit 0
}

$previousDataRoot = $env:STARVISION_BACKEND_DATA_ROOT
$previousOrigins = $env:STARVISION_BACKEND_ALLOWED_ORIGINS
$previousCodeIdentity = $env:STARVISION_CODE_IDENTITY
$previousProxyTarget = $env:VITE_API_PROXY_TARGET

try {
    # Start-Process inherits the current environment at process creation time.
    # Passing executable paths and arguments separately avoids quoting paths into
    # a second PowerShell command string.
    $env:STARVISION_BACKEND_DATA_ROOT = $RuntimeDataPath
    $env:STARVISION_BACKEND_ALLOWED_ORIGINS = $frontendUrl
    Start-Process -FilePath $resolvedPython -WorkingDirectory $projectRoot -ArgumentList @('-m', 'uvicorn', 'backend.api.main:app', '--host', '127.0.0.1', '--port', "$ApiPort")

    $env:STARVISION_CODE_IDENTITY = $codeIdentity
    Start-Process -FilePath $resolvedPython -WorkingDirectory $projectRoot -ArgumentList @('-m', 'backend.worker.main', '--mode', 'real', '--config', 'configs/default.yaml')

    $env:VITE_API_PROXY_TARGET = $apiUrl
    Start-Process -FilePath $npmCommand.Source -WorkingDirectory $frontendRoot -ArgumentList @('run', 'dev', '--', '--host', '127.0.0.1', '--port', "$FrontendPort", '--strictPort')
}
finally {
    $env:STARVISION_BACKEND_DATA_ROOT = $previousDataRoot
    $env:STARVISION_BACKEND_ALLOWED_ORIGINS = $previousOrigins
    $env:STARVISION_CODE_IDENTITY = $previousCodeIdentity
    $env:VITE_API_PROXY_TARGET = $previousProxyTarget
}

Write-Host 'Started API, real Worker, and frontend in separate windows.' -ForegroundColor Green
Write-Host "Frontend: $frontendUrl"
Write-Host "API docs: $apiUrl/docs"
Start-Sleep -Seconds 5
Start-Process $frontendUrl
