<#
.SYNOPSIS
  Strata-SpecPipe v0.1.0-alpha preset: Single-GPU Windows 11 RDNA 2 (RX 6800 / gfx1030, Plain --spec 2).
.DESCRIPTION
  Runs Qwen4-35B-A3B (e.g. unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_S, 100% VRAM resident on 16 GB NVMe SSD)
  on a single AMD RDNA 2 (gfx1030/gfx1031) GPU using native Wave32 COv5 HIP 5.7 kernels.
  Verified on Windows 11 + NVMe SSD (RX 6800 16 GB):
    - tech: 90.64 avg / 91.19 best tok/s (+5.1% vs official upstream Strata v0.2.28 86.26 tok/s)
    - code: 83.41 avg / 83.98 best tok/s (+2.7% vs official upstream Strata v0.2.28 81.24 tok/s)
  Note: Always store GGUF / pack / PLE files on an NVMe SSD (not HDD).
#>
[CmdletBinding()]
param(
    [string]$StrataExe = ".\strata.exe",
    [string]$PackDir = ".\pack",
    [string]$NativeGguf = ".\trunk40.gguf",
    [string]$PleGguf = ".\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    [string]$ExpertProfile = ".\expert-profile-40x256.bin",
    [string]$HipVisibleDevices = "0",
    [string]$RocblasLibrary = "",
    [string]$HipSdkBin = "",
    [int]$Spec = 2,
    [int]$Prefill = 2048,
    [int]$MaxContext = 32768,
    [int]$VramReserveMib = 512,
    [int]$AdaptSwaps = 0,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$presetEnv = [ordered]@{
    "STRATA_PRIMARY_DEVICE" = "0"
    "STRATA_WDDM_BUDGET" = "0"
    "STRATA_RESIDENT_HEADROOM_GIB" = "2"
    "STRATA_RESIDENT_PIN" = "0"
    "STRATA_GDN_OUT_NORM_128" = "0"
    "STRATA_VK_SELFTEST" = "0"
    "STRATA_VERIFY_ASYNC_LAUNCH" = "1"
    "STRATA_EXPERT_REPACK_W32" = "1"
    "STRATA_EXPERT_REPACK_W32_NT" = "1"
    "STRATA_MOE_RDNA2_OPT" = "1"
    "STRATA_MOE_SH9_EXACT" = "1"
    "STRATA_MOE_HITS_VEC4" = "1"
    "STRATA_GU_SWIGLU" = "1"
    "STRATA_DOWN_512" = "1"
    "STRATA_HIP_EXP8_ALL" = "1"
    "STRATA_RDNA_KQ_ALL" = "1"
    "STRATA_RDNA_PAIR" = "1"
    "STRATA_RDNA_Q4K_EXACT_LDS" = "1"
    "STRATA_RDNA_Q6K_LDS" = "1"
    "STRATA_MMVQ_RDNA2_IL" = "2"
    "STRATA_B6_MMVQ_ROWS" = "1"
    "STRATA_MMVF_WAVE" = "1"
    "STRATA_MMVF_WAVE_EXACT58" = "1"
    "STRATA_HEAD_ARGMAX_GRID" = "480"
    "STRATA_HEAD_FUSED_ARGMAX" = "1"
    "STRATA_HEAD_MIX_MULTI" = "1"
    "STRATA_EMBED_VRAM" = "1"
    "STRATA_GDN_SPLIT" = "1"
    "STRATA_GDN_W1" = "1"
    "STRATA_GDN_PAIR_QKVZ" = "1"
    "STRATA_GDN_COMMIT_BATCH" = "1"
    "STRATA_GDN_STEP_V3_W32" = "1"
    "STRATA_FUSE_CONVAB" = "1"
    "STRATA_QSA_ATTN_V3" = "1"
    "STRATA_QSA_ROWS" = "1"
    "STRATA_ATTN_V3" = "1"
    "STRATA_ATTN_MERGE_V2" = "1"
    "STRATA_ROUTER_WAVE" = "1"
    "STRATA_ROUTER_WAVE_EXACT58" = "1"
    "STRATA_ROUTER_WAVE_TSUM" = "1"
    "STRATA_ROUTER_WAVE_RPB1_MAX" = "512"
    "STRATA_ROUTER_WAVE_MIN_NOUT" = "1"
    "STRATA_ROUTER_TOPK_FAST" = "1"
    "STRATA_ROUTER_FUSED_PLAN" = "1"
    "STRATA_ROUTER_FUSED_V3" = "1"
    "STRATA_GR_EXACT_V2" = "1"
    "STRATA_GR_NORM_FAST" = "1"
    "STRATA_PLE_BATCH" = "1"
    "STRATA_PLE_FUSE4" = "1"
    "STRATA_DF_PLE" = "1"
    "STRATA_NORM_ROPE" = "1"
    "STRATA_SH_Q8_REUSE" = "1"
    "STRATA_LFUSE" = "1"
    "STRATA_QFUSE" = "1"
    "STRATA_TSUM" = "1"
    "STRATA_SMALL_UNR" = "3"
    "STRATA_VERIFY_QDEDUP" = "1"
    "STRATA_VK_DPP" = "1"
    "STRATA_WDDM_FLUSH_US" = "250"
}

foreach ($k in $presetEnv.Keys) {
    Set-Item -Path ("Env:" + $k) -Value $presetEnv[$k]
}
$env:HIP_VISIBLE_DEVICES = $HipVisibleDevices
if ($RocblasLibrary) {
    $env:ROCBLAS_TENSILE_LIBPATH = $RocblasLibrary
}
if ($HipSdkBin) {
    $env:PATH = "$HipSdkBin;$($env:PATH)"
}

$cliArgs = @(
    "--serve",
    "--pack", $PackDir,
    "--native", $NativeGguf,
    "--native-dense-gguf", $NativeGguf,
    "--ple-gguf", $PleGguf,
    "--expert-profile", $ExpertProfile,
    "--expert-cache", "auto",
    "--resident-experts",
    "--max-context", "$MaxContext",
    "--kv", "int8",
    "--vram-reserve-mib", "$VramReserveMib",
    "--prefill", "$Prefill",
    "--lookup-max-t", "0",
    "--adapt-swaps", "$AdaptSwaps",
    "--host-core", "last",
    "--pipeline-windows", "0",
    "--spec", "$Spec"
) + $ExtraArgs

if ($DryRun) {
    Write-Host "[Preset] amd-single-rx6800-plain (env=$($presetEnv.Count), HIP_VISIBLE_DEVICES=$HipVisibleDevices, Spec=$Spec)"
    Write-Host "[Cmd] $StrataExe $($cliArgs -join ' ')"
    exit 0
}

foreach ($reqPath in @($StrataExe, $PackDir, $NativeGguf, $PleGguf, $ExpertProfile)) {
    if (-not (Test-Path -LiteralPath $reqPath)) {
        Write-Error "Missing required path: $reqPath (pass explicit path parameter or run -DryRun)"
        exit 1
    }
}

& $StrataExe @cliArgs
exit $LASTEXITCODE
