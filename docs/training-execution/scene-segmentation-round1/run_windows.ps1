[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Stage,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = 'Stop'
$python = $env:STARVISION_PYTHON
if ([string]::IsNullOrWhiteSpace($python) -or -not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Set STARVISION_PYTHON to the approved environment interpreter.'
}
$control = Join-Path $PSScriptRoot 'control.py'
& $python $control $Stage @RemainingArgs
exit $LASTEXITCODE
