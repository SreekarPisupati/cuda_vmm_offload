$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Art = Join-Path $Root "artifacts"
New-Item -ItemType Directory -Force -Path $Art | Out-Null

$Exe = Join-Path $Root "build\dma_profiler.exe"
if (-not (Test-Path $Exe)) {
    throw "dma_profiler.exe not found; run build.ps1 first."
}

Write-Host "=== 1. compute-sanitizer memcheck + leak-check ==="
compute-sanitizer --tool memcheck --leak-check full "$Exe" 64 | Tee-Object -FilePath (Join-Path $Art "compute_sanitizer.txt")

$Nsys = "C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.1.3\target-windows-x64\nsys.exe"
if (Test-Path $Nsys) {
    Write-Host "=== 2. Nsight Systems (nsys) trace + stats ==="
    $NsysOut = Join-Path $Art "dma_overlap"
    & $Nsys profile --force-overwrite=true --trace=cuda --stats=true -o "$NsysOut" "$Exe" 256 | Tee-Object -FilePath (Join-Path $Art "nsys_summary.txt")
} else {
    Write-Warning "nsys.exe not found at $Nsys"
}

$Ncu = "C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.2.1\ncu.bat"
if (Test-Path $Ncu) {
    Write-Host "=== 3. Nsight Compute (ncu) kernel roofline ==="
    & $Ncu --kernel-name fma_compute_kernel --launch-count 1 --section SpeedOfLight "$Exe" 256 | Tee-Object -FilePath (Join-Path $Art "ncu_fma.txt")
} else {
    Write-Warning "ncu.bat not found at $Ncu"
}
