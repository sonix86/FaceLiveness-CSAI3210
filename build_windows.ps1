#Requires -Version 5.1

[CmdletBinding()]
param(
    [string]$PythonExe = (Join-Path $PSScriptRoot '.build-venv\Scripts\python.exe'),
    [ValidatePattern('^FaceLiveness(?:-[0-9A-Za-z]+)*$')]
    [string]$AppName = 'FaceLiveness'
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
import cv2
import mediapipe
import onnxruntime
import PyInstaller
import tkinter
import torch
import torchvision

if torch.version.cuda is not None or torch.version.hip is not None:
    raise SystemExit('Install the PyTorch CPU wheels in the build environment.')
if not hasattr(cv2, 'FaceDetectorYN') or not all(
    hasattr(mediapipe.tasks.vision, task)
    for task in ('FaceLandmarker', 'HandLandmarker', 'ImageSegmenter')
):
    raise SystemExit('Install OpenCV with YuNet and MediaPipe Tasks for this build.')
if 'CPUExecutionProvider' not in onnxruntime.get_available_providers():
    raise SystemExit('Install ONNX Runtime with the CPU execution provider.')
'@

$assetsDirectory = Join-Path $repo 'liveness\assets'
foreach ($modelFile in @(
    'face_detection_yunet_2023mar.onnx', 'face_landmarker.task', 'hand_landmarker.task',
    'face_attrib_net.onnx', 'face_attrib_net.data', 'hair_segmenter.tflite', 'haarcascade_profileface.xml',
    'ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
)) {
    $modelPath = Join-Path $assetsDirectory $modelFile
    if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
        throw "Model file is missing: $modelPath"
    }
}

Push-Location -LiteralPath $repo
try {
    $probe | & $python.Path -I -
    if ($LASTEXITCODE -ne 0) {
        throw "Build dependency check failed for $($python.Path)."
    }
    $buildArguments = @(
        '-I', '-m', 'PyInstaller',
        '--name', $appName,
        '--onedir', '--windowed', '--noupx', '--noconfirm',
        '--distpath', $distDirectory,
        '--workpath', $workDirectory,
        '--specpath', $workDirectory,
        '--add-data', "${assetsDirectory}:liveness/assets",
        '--collect-binaries', 'mediapipe',
        '--collect-binaries', 'onnxruntime',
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
