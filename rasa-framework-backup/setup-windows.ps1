param(
    [string]$ProjectPath = $PSScriptRoot,
    [string]$VenvPath = (Join-Path $env:USERPROFILE 'sgp-venv')
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with code $LASTEXITCODE. Setup stopped."
    }
}

$requirements = Join-Path $ProjectPath 'requirements.txt'
if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) {
    throw 'Place this script beside requirements.txt, or supply -ProjectPath.'
}

$scripts = Join-Path $VenvPath 'Scripts'
$venvPython = Join-Path $scripts 'python.exe'
$checkPython = "import struct, sys; print(sys.version.split()[0]); sys.exit(0 if (sys.version_info[:2] == (3, 10) and struct.calcsize('P') == 8) else 'This project requires 64-bit Python 3.10.')"

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if ((Test-Path -LiteralPath $VenvPath) -and
        -not (Test-Path -LiteralPath (Join-Path $VenvPath 'pyvenv.cfg'))) {
        throw "This path already exists and is not a virtual environment: $VenvPath"
    }

    $python310 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\python.exe'
    $pythonArgs = @()
    if (-not (Test-Path -LiteralPath $python310 -PathType Leaf)) {
        $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
        if (-not $launcher) {
            throw 'Install 64-bit Python 3.10 before running this script.'
        }
        $python310 = $launcher.Source
        $pythonArgs = @('-3.10')
    }

    Invoke-Checked $python310 ($pythonArgs + @('-c', $checkPython))
    Invoke-Checked $python310 ($pythonArgs + @('-m', 'venv', $VenvPath))
}

Invoke-Checked $venvPython @('-c', $checkPython)
Write-Host "Installing into $VenvPath"
$log = Join-Path $VenvPath 'pip-install.log'
$pip = @('-m', 'pip', '--disable-pip-version-check', '--log', $log)
Write-Host "Installation log: $log"

# Prepare the compatible build tools before pip resolves the Rasa dependencies.
Invoke-Checked $venvPython ($pip + @('install', 'setuptools==70.3.0'))
Invoke-Checked $venvPython ($pip + @('install', '-r', $requirements, 'setuptools==70.3.0'))
Invoke-Checked $venvPython @('-m', 'pip', 'check')
Invoke-Checked (Join-Path $scripts 'rasa.exe') @('--version')

Write-Host "Setup complete. Use $scripts when launching the project."
