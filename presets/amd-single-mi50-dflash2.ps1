<#
.SYNOPSIS
  Strata-SpecPipe v0.1.0-alpha preset: Single-GPU Windows 11 Vega 20 / MI50 / Radeon Pro VII (gfx906, DFlash2 or Plain).
.DESCRIPTION
  Runs Qwen4-35B-A3B (unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_S, 100% VRAM resident on 16 GB NVMe SSD)
  on native Wave64 gfx906 (Instinct MI50 / MI60 / Radeon VII / Radeon Pro VII) under Windows 11
  using COv5 HIP 5.7 — cards unsupported on official upstream Windows Strata.
  Supports -Mode dflash2 (default, --draft dflash2 --df2-head-q4) and -Mode plain (--spec 2).
  Verified on Windows 11 + NVMe SSD (Radeon Pro VII / MI50 16 GB, 384/384 MATCH, r1 == r2, 0/0 blobs):
    - 130 W SPPT cap (dflash2): tech 110.89 avg / 111.75 best tok/s (93.0 W avg / 80 C), code 95.41 / 95.86
    - Stock 190 W no-cap (dflash2): tech 132.62 avg / 133.63 best tok/s (132.4 W avg / 92 C), code 110.88 / 112.00
    - Plain (--spec 2): 130 W 75.02 / 75.69 tok/s; Stock 190 W 82.81 / 78.17 tok/s
  Note: Always store GGUF / pack / PLE / drafter files on an NVMe SSD (not HDD).
#>
[CmdletBinding()]
param(
    [ValidateSet("dflash2", "plain")]
    [string]$Mode = "dflash2",
    [string]$StrataExe = ".\strata.exe",
    [string]$PackDir = ".\pack",
    [string]$NativeGguf = ".\trunk40.gguf",
    [string]$PleGguf = ".\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    [string]$ExpertProfile = ".\expert-profile-40x256.bin",
    [string]$DraftModel = ".\qwen4-dflash2-q4_0.df2p",
    [string]$DraftVocab = ".\draft_vocab_64k_envi.bin",
    [string]$HipVisibleDevices = "0",
    [string]$RocblasLibrary = "",
    [string]$HipSdkBin = "",
    [double]$DraftConf = 0.30,
    [int]$Spec = 8,
    [double]$SpecMinP = 0.10,
    [int]$SuffixDraft = 4,
    [int]$Prefill = 2048,
    [int]$MaxContext = 32768,
    [int]$VramReserveMib = 512,
    [int]$AdaptSwaps = 0,
    [switch]$NoDf2HeadQ4,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$isDf2 = ($Mode -eq "dflash2")
$presetEnv = [ordered]@{
    "STRATA_PRIMARY_DEVICE" = "0"
    "STRATA_WDDM_BUDGET" = "0"
    "STRATA_RESIDENT_HEADROOM_GIB" = "2"
    "STRATA_RESIDENT_PIN" = "0"
    "STRATA_GDN_OUT_NORM_128" = "0"
    "STRATA_VK_SELFTEST" = "0"
    "STRATA_VERIFY_ASYNC_LAUNCH" = $(if ($isDf2) { "1" } else { "0" })
    "STRATA_EXPERT_REPACK_W64" = "1"
    "STRATA_MOE_SH9_EXACT" = "1"
    "STRATA_MOE_HITS_VEC4" = "1"
    "STRATA_GU_SWIGLU" = "1"
    "STRATA_DOWN_512" = "1"
    "STRATA_GFX906_EXP8" = "1"
    "STRATA_Q6K_REPACK_W64" = "1"
    "STRATA_Q4K_REPACK_W64" = "1"
    "STRATA_W64_MMVQ_V2" = "1"
    "STRATA_W64_HEAD_V2" = "1"
    "STRATA_GFX906_ATTN_SWIZZLE" = "1"
    "STRATA_GFX906_ATTN_REDUCE12" = "1"
    "STRATA_GFX906_ATTN_PRE75_NC4" = "1"
    "STRATA_VK_RAP_M8_W64" = "1"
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
    "STRATA_GDN_STEP_V3_W64" = "1"
    "STRATA_FUSE_CONVAB" = "1"
    "STRATA_GDN_FUSE_NORM" = "1"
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
    "STRATA_WDDM_FLUSH_US" = "0"
}

if ($isDf2) {
    $presetEnv["STRATA_DF2_ATTN_FP16"] = "1"
    $presetEnv["STRATA_DF2_ATTN_V2"] = "1"
    $presetEnv["STRATA_DF2_ATTN_V5_F16KV"] = "1"
    $presetEnv["STRATA_DF2_ATTN_CHUNK32"] = "1"
    $presetEnv["STRATA_DF2_CONV_FAST"] = "1"
    $presetEnv["STRATA_DF2_CTX_FUSE"] = "1"
    $presetEnv["STRATA_DF2_GEMM_LDS"] = "1"
    $presetEnv["STRATA_DF2_Q4_FAST"] = "1"
    $presetEnv["STRATA_DF2_Q4_REPACK"] = "1"
    $presetEnv["STRATA_DF2_Q8_HIP_AUTO"] = "1"
    $presetEnv["STRATA_DF2_HEAD_Q4K"] = "1"
    $presetEnv["STRATA_DF2_HEAD_RDNA"] = "0"
    $presetEnv["STRATA_DF2_PRIO"] = "1"
    $presetEnv["STRATA_DF2_ADAPT_CAP"] = "1"
    $presetEnv["STRATA_DF2_CAL_ISO"] = "1"
    $presetEnv["STRATA_DF2_TAP_DEV"] = "1"
    $presetEnv["STRATA_DF2_RING_LOG"] = "0"
    $presetEnv["STRATA_DF2_EAGER_CTX"] = "1"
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
    "--pipeline-windows", "0"
)

if ($isDf2) {
    $cliArgs += @(
        "--draft", "dflash2",
        "--draft-model", $DraftModel,
        "--draft-tap", "block-input",
        "--draft-fallback", "none",
        "--draft-cap", "8",
        "--spec", "$Spec",
        "--draft-conf", ("{0:0.00}" -f $DraftConf),
        "--spec-min-p", ("{0:0.00}" -f $SpecMinP),
        "--suffix-draft", "$SuffixDraft",
        "--lookup-chain", "0"
    )
    if (-not $NoDf2HeadQ4) {
        $cliArgs += "--df2-head-q4"
    }
    if ($DraftVocab) {
        $cliArgs += @("--mtp-draft-vocab", $DraftVocab)
    }
} else {
    $plainSpec = if ($PSBoundParameters.ContainsKey("Spec")) { $Spec } else { 2 }
    $cliArgs += @("--spec", "$plainSpec")
}

$cliArgs += $ExtraArgs

if ($DryRun) {
    Write-Host "[Preset] amd-single-mi50-dflash2 (mode=$Mode, env=$($presetEnv.Count), HIP_VISIBLE_DEVICES=$HipVisibleDevices)"
    Write-Host "[Cmd] $StrataExe $($cliArgs -join ' ')"
    exit 0
}

$reqPaths = @($StrataExe, $PackDir, $NativeGguf, $PleGguf, $ExpertProfile)
if ($isDf2) {
    $reqPaths += $DraftModel
    if ($DraftVocab) { $reqPaths += $DraftVocab }
}
foreach ($reqPath in $reqPaths) {
    if (-not (Test-Path -LiteralPath $reqPath)) {
        Write-Error "Missing required path: $reqPath (pass explicit path parameter or run -DryRun)"
        exit 1
    }
}

& $StrataExe @cliArgs
exit $LASTEXITCODE
