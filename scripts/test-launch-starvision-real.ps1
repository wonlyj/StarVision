$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$launcherPath = Join-Path $PSScriptRoot 'launch-starvision-real.ps1'
$cmdPath = Get-ChildItem -LiteralPath $projectRoot -Filter '*StarVision*.cmd' -File |
    Select-Object -First 1 -ExpandProperty FullName

function Assert-True {
    param(
        [Parameter(Mandatory)]
        [bool]$Condition,
        [Parameter(Mandatory)]
        [string]$Message
    )

    if (-not $Condition) {
        throw "ASSERTION FAILED: $Message"
    }
}

Assert-True (Test-Path -LiteralPath $launcherPath) 'PowerShell launcher must exist under scripts/.'
Assert-True ([bool]$cmdPath) 'CMD launcher must exist at the repository root.'

$launcherText = Get-Content -LiteralPath $launcherPath -Raw
$cmdText = Get-Content -LiteralPath $cmdPath -Raw

Assert-True ($launcherText -notmatch '(?im)^\s*\$pythonExe\s*=\s*[''"][A-Za-z]:\\') 'Launcher must not hard-code a drive-specific Python path.'
Assert-True ($launcherText -match '\$projectRoot\s*=\s*Split-Path\s+-Parent\s+\$PSScriptRoot') 'Launcher must resolve the repository root from scripts/.'
Assert-True ($launcherText -notmatch 'Get-ChildItem.+-Recurse') 'Launcher must not search the user Desktop recursively.'
Assert-True ($cmdText -match 'scripts\\launch-starvision-real\.ps1') 'CMD launcher must call the repository scripts launcher.'
Assert-True ($launcherText -match '\[int\]\$ApiPort') 'Launcher must support an isolated API port for smoke tests.'
Assert-True ($launcherText -match '\[int\]\$FrontendPort') 'Launcher must support an isolated frontend port for smoke tests.'
Assert-True ($launcherText -match '\[switch\]\$SmokeTest') 'Launcher must provide a self-cleaning smoke-test mode.'
Assert-True ($launcherText -notmatch "'-Command'") 'Launcher must not interpolate paths into PowerShell command strings.'
Assert-True ($launcherText -match 'Start-Process\s+-FilePath\s+\$resolvedPython') 'Launcher must pass the Python executable directly to Start-Process.'

$pythonCommand = Get-Command python -ErrorAction Stop
$validationOutput = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcherPath -ValidateOnly -PythonExe $pythonCommand.Source -ApiPort 18080 -FrontendPort 15173 -RuntimeDataPath ".tmp/launcher'path" 2>&1
Assert-True ($LASTEXITCODE -eq 0) "ValidateOnly must exit successfully. Output: $($validationOutput -join [Environment]::NewLine)"
Assert-True (($validationOutput -join [Environment]::NewLine) -match 'Validation completed successfully') 'ValidateOnly must report successful validation.'
Assert-True (($validationOutput -join [Environment]::NewLine) -match 'http://127\.0\.0\.1:18080') 'ValidateOnly must report the selected API URL.'
Assert-True (($validationOutput -join [Environment]::NewLine) -match 'http://127\.0\.0\.1:15173') 'ValidateOnly must report the selected frontend URL.'

Write-Host 'Launcher portability tests passed.' -ForegroundColor Green
