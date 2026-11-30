param(
    [string]$Arch = "fat",       # "fat" (all 6 RDNA 4+3 archs) or single arch e.g. "gfx1201"
    [switch]$AuditArchs,         # Audit VGPR/SGPR spills across all 6 RDNA 4+3 archs
    [string]$OutExe = "",
    [string]$RocmRoot = ""
)

$ErrorActionPreference = "Stop"
$srcDir  = $PSScriptRoot
$rootDir = Split-Path -Parent $srcDir
if ([string]::IsNullOrWhiteSpace($OutExe)) {
    $OutExe = Join-Path $rootDir "out\rdna_cosyvoice.exe"
}
if ([string]::IsNullOrWhiteSpace($RocmRoot)) {
    if ($env:ROCM_SDK_DEVEL) {
        $RocmRoot = $env:ROCM_SDK_DEVEL
    } elseif ($env:HIP_PATH) {
        $RocmRoot = $env:HIP_PATH
    } elseif ($env:ROCM_PATH) {
        $RocmRoot = $env:ROCM_PATH
    } elseif ($env:ProgramFiles -and (Test-Path (Join-Path $env:ProgramFiles "AMD\ROCm"))) {
        $ver = Get-ChildItem (Join-Path $env:ProgramFiles "AMD\ROCm") -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($ver) { $RocmRoot = $ver.FullName }
    }
}

$clang = Join-Path $RocmRoot "lib\llvm\bin\clang++.exe"
$mainHip = Join-Path $srcDir "rdna_cosyvoice.hip"
$allArchs = @("gfx1200", "gfx1201", "gfx1100", "gfx1101", "gfx1102", "gfx1103")

if (-not (Test-Path $clang)) {
    throw "ROCm clang++ not found at: $clang (set -RocmRoot or ROCM_SDK_DEVEL)"
}

if ($AuditArchs) {
    Write-Host "================ RDNA 4 + RDNA 3 ZERO-SPILL ISA AUDIT ================" -ForegroundColor Cyan
    $tmpAsm = Join-Path (Split-Path -Parent $OutExe) "_isa_audit"
    New-Item -ItemType Directory -Force -Path $tmpAsm | Out-Null
    $totalSpills = 0

    try {
        foreach ($a in $allArchs) {
            $asmFile = Join-Path $tmpAsm "rdna_cosyvoice_$a.s"
            & $clang -O3 -std=c++20 -D_CRT_SECURE_NO_WARNINGS -Wno-ignored-attributes --cuda-device-only -S `
                "--offload-arch=$a" -I"$RocmRoot\include" -I"$srcDir" -x hip "$mainHip" -o "$asmFile"
            if ($LASTEXITCODE -ne 0) {
                throw "Device ISA compilation failed for $a!"
            }
            $lines = Get-Content $asmFile
            $nKernels = 0
            $maxVgpr = 0
            $maxSgpr = 0
            $vgprSpills = 0
            $sgprSpills = 0
            $curKernel = ""
            $spillList = @()

            foreach ($ln in $lines) {
                if ($ln -match "^\s*\.name:\s*(.+)$") {
                    $curKernel = $Matches[1].Trim()
                    $nKernels++
                } elseif ($ln -match "^\s*\.vgpr_count:\s*(\d+)") {
                    $v = [int]$Matches[1]; if ($v -gt $maxVgpr) { $maxVgpr = $v }
                } elseif ($ln -match "^\s*\.sgpr_count:\s*(\d+)") {
                    $s = [int]$Matches[1]; if ($s -gt $maxSgpr) { $maxSgpr = $s }
                } elseif ($ln -match "^\s*\.vgpr_spill_count:\s*(\d+)") {
                    $sp = [int]$Matches[1]
                    if ($sp -gt 0) { $vgprSpills += $sp; $spillList += "${curKernel}(VGPR_Spill=$sp)" }
                } elseif ($ln -match "^\s*\.sgpr_spill_count:\s*(\d+)") {
                    $sp = [int]$Matches[1]
                    if ($sp -gt 0) { $sgprSpills += $sp; $spillList += "${curKernel}(SGPR_Spill=$sp)" }
                }
            }
            if ($nKernels -lt 20) {
                throw "ISA Audit parser anomaly for ${a}: parsed only $nKernels kernels!"
            }
            $gen = if ($a.StartsWith("gfx12")) { "RDNA 4" } else { "RDNA 3" }
            $status = if ($vgprSpills -eq 0 -and $sgprSpills -eq 0) { "PASS (ZERO SPILL)" } else { "FAIL ($($spillList -join ', '))" }
            Write-Host ("[{0}] {1,-7} | kernels={2,2} | max_VGPR={3,3} | max_SGPR={4,3} | VGPR_Spill={5} | SGPR_Spill={6} | {7}" -f `
                $gen, $a, $nKernels, $maxVgpr, $maxSgpr, $vgprSpills, $sgprSpills, $status)
            $totalSpills += ($vgprSpills + $sgprSpills)
        }
    } finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpAsm
    }
    if ($totalSpills -gt 0) {
        throw "ISA Audit FAILED: detected $totalSpills register spills across RDNA 4+3 targets!"
    }
    Write-Host "================ ALL 6 RDNA 4+3 TARGETS PASSED ZERO-SPILL AUDIT! ================" -ForegroundColor Green
}

$archFlags = @()
if ($Arch -eq "fat") {
    foreach ($a in $allArchs) { $archFlags += "--offload-arch=$a" }
    Write-Host "[BUILD] Compiling RDNA 4+3 Fat Binary ($($allArchs -join ', ')) -> $OutExe"
} else {
    $archFlags += "--offload-arch=$Arch"
    Write-Host "[BUILD] Compiling Single-Arch ($Arch) -> $OutExe"
}

$outDir = Split-Path -Parent $OutExe
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$t0 = Get-Date
& $clang -O3 -std=c++20 -D_CRT_SECURE_NO_WARNINGS -Wno-ignored-attributes @archFlags `
    -I"$RocmRoot\include" -I"$srcDir" -x hip "$mainHip" `
    -x none "$RocmRoot\lib\amdhip64.lib" "$RocmRoot\lib\rocblas.lib" -lws2_32 -lshell32 -o "$OutExe"

if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}
$dt = ((Get-Date) - $t0).TotalSeconds
$szMb = [math]::Round((Get-Item $OutExe).Length / 1MB, 2)
Write-Host ("[BUILD] SUCCESS: {0} ({1} MB) built in {2:F1}s" -f $OutExe, $szMb, $dt) -ForegroundColor Green
