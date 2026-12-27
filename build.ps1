$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# Locate MSVC vcvars64.bat if cl.exe is not in PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vcvars = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $vcvars) {
        throw "Could not find vcvars64.bat for MSVC cl.exe"
    }
    $envDump = cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($line in $envDump) {
        if ($line -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

Write-Host "Building vmm_core.dll..."
nvcc -std=c++17 -O2 -shared -arch=sm_89 `
    -I"$Root\csrc" `
    "$Root\csrc\vmm_core.cu" `
    "$Root\csrc\vmm_ipc_linux.cpp" `
    -lcuda -lcudart `
    -o "$BuildDir\vmm_core.dll"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building dma_profiler.exe..."
nvcc -std=c++17 -O2 -arch=sm_89 `
    -I"$Root\csrc" `
    "$Root\csrc\dma_profiler.cu" `
    -lcuda -lcudart `
    -o "$BuildDir\dma_profiler.exe"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Build succeeded: $BuildDir"
