#Requires -Version 5.1

[CmdletBinding()]
param(
    [string]$PythonExe = (Join-Path $PSScriptRoot '.build-venv\Scripts\python.exe')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path -LiteralPath $PSScriptRoot).ProviderPath
$entryPoint = Join-Path $repo 'liveness_desktop.py'
if (-not (Test-Path -LiteralPath $entryPoint -PathType Leaf)) {
    throw "Desktop entry point is missing: $entryPoint"
}
$python = Get-Command -Name $PythonExe -CommandType Application -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($null -eq $python) {
    throw "Build Python is missing: $PythonExe. Pass -PythonExe with the path to the prepared build environment."
}

$appName = 'FaceLiveness'
$distDirectory = Join-Path $repo 'dist'
$workDirectory = Join-Path $repo 'build'
$appDirectory = Join-Path $distDirectory $appName
$workAppDirectory = Join-Path $workDirectory $appName
$specPath = Join-Path $workDirectory "$appName.spec"
$executable = Join-Path $appDirectory "$appName.exe"

# PyInstaller replaces its existing output folder. Keep generated paths within this repository.
foreach ($generatedPath in @($distDirectory, $appDirectory, $workDirectory, $workAppDirectory, $specPath)) {
    $existing = Get-Item -LiteralPath $generatedPath -Force -ErrorAction SilentlyContinue
    if ($null -ne $existing -and ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Move or rename the link at $generatedPath before building."
    }
}

foreach ($localData in @('data', 'runs')) {
    $localDataPath = Join-Path $appDirectory $localData
    if (Test-Path -LiteralPath $localDataPath) {
        throw "Back up and move $localDataPath before replacing the application folder."
    }
}

$probe = @'
import json
from pathlib import Path

import cv2
import PyInstaller
import tkinter
import torch
import torchvision

if torch.version.cuda is not None or torch.version.hip is not None:
    raise SystemExit('Install the PyTorch CPU wheels in the build environment.')

cascade = Path(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
print(json.dumps(str(cascade.resolve(strict=True))))
'@

Push-Location -LiteralPath $repo
try {
    $cascadeJson = $probe | & $python.Path -I -
    if ($LASTEXITCODE -ne 0) {
        throw "Build dependency check failed for $($python.Path)."
    }
    $cascadePath = ConvertFrom-Json -InputObject $cascadeJson
    $buildArguments = @(
        '-I', '-m', 'PyInstaller',
        '--name', $appName,
        '--onedir', '--windowed', '--noupx', '--noconfirm',
        '--distpath', $distDirectory,
        '--workpath', $workDirectory,
        '--specpath', $workDirectory,
        '--add-data', "${cascadePath}:cv2/data",
        $entryPoint
    )
    & $python.Path @buildArguments
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
        throw "PyInstaller did not create $executable."
    }
    Write-Output $executable
}
finally {
    Pop-Location
}
