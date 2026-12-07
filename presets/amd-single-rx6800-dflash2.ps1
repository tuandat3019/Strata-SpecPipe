<#
.SYNOPSIS
  Strata-SpecPipe v0.1.0-alpha preset: Single-GPU Windows 11 RDNA 2 (RX 6800 / gfx1030, DFlash2).
.DESCRIPTION
  Runs Qwen4-35B-A3B (e.g. unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_S, 100% VRAM resident on 16 GB NVMe SSD)
  with DFlash2 (--draft dflash2 --df2-head-q4 --draft-cap 6 --spec 6) on a single AMD RDNA 2
  (gfx1030/gfx1031) GPU using native Wave32 COv5 HIP 5.7 kernels.
  Sets GPU_MAX_HW_QUEUES=8 explicitly (also auto-applied by strata.exe in single-GPU DFlash2 mode)
  to prevent Windows HIP 5.7 WDDM PAL submission failures (palvirtual.cpp:408) at T >= 2.
  Verified on Windows 11 + NVMe SSD (RX 6800 16 GB, 384/384 MATCH, r1 == r2, 0/0 RAM/file blobs):
    - tech: 155.42 avg / 155.53 best tok/s (2.96x vs official upstream v0.2.28 MTP 52.52, 1.80x vs Plain 86.26)
    - code: 125.69 avg / 129.14 best tok/s (2.36x vs official upstream v0.2.28 MTP 53.24)
  Note: Always store GGUF / pack / PLE / drafter files on an NVMe SSD (not HDD).
#>
[CmdletBinding()]
param(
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
    [int]$DraftCap = 6,
    [int]$Spec = 6,
    [double]$SpecMinP = 0.10,
    [int]$SuffixDraft = 4,
    [int]$Prefill = 2048,
    # 16384 + STRATA_EMBED_VRAM=0 keeps ~2.33 GiB free VRAM on Windows 11 display GPUs (pass -MaxContext 32768 on headless cards)
    [int]$MaxContext = 16384,
    [int]$VramReserveMib = 512,
    [int]$AdaptSwaps = 0,
    [switch]$NoDf2HeadQ4,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$presetEnv = [ordered]@{
    "GPU_MAX_HW_QUEUES" = "8"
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
    # Keep token embeddings in host RAM (+273 MiB free VRAM -> ~2.2-2.4 GiB headroom)
    # so 16 GB Windows 11 display GPUs avoid WDDM prefill paging while keeping 10,240/10,240 experts resident
    "STRATA_EMBED_VRAM" = "0"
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
    "STRATA_WDDM_FLUSH_US" = "0"
    "STRATA_DF2_ATTN_FP16" = "1"
    "STRATA_DF2_ATTN_V2" = "1"
    "STRATA_DF2_ATTN_V5_F16KV" = "1"
    "STRATA_DF2_ATTN_CHUNK32" = "1"
    "STRATA_DF2_CONV_FAST" = "1"
    "STRATA_DF2_CTX_FUSE" = "1"
    "STRATA_DF2_GEMM_LDS" = "1"
    "STRATA_DF2_Q4_FAST" = "1"
    "STRATA_DF2_Q4_REPACK" = "1"
    "STRATA_DF2_Q8_HIP_AUTO" = "1"
    "STRATA_DF2_HEAD_Q4K" = "1"
    "STRATA_DF2_HEAD_RDNA" = "1"
    "STRATA_DF2_HEAD_REPACK" = "1"
    "STRATA_DF2_HEAD_REPACK_V2" = "1"
    "STRATA_DF2_HEAD_FUSED_TOPK" = "1"
    "STRATA_DF2_PRIO" = "1"
    "STRATA_DF2_ADAPT_CAP" = "1"
    "STRATA_DF2_CAL_ISO" = "1"
    "STRATA_DF2_TAP_DEV" = "1"
    "STRATA_DF2_RING_LOG" = "0"
    "STRATA_DF2_EAGER_CTX" = "0"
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
    "--draft", "dflash2",
    "--draft-model", $DraftModel,
    "--draft-tap", "block-input",
    "--draft-fallback", "none",
    "--draft-cap", "$DraftCap",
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
$cliArgs += $ExtraArgs

if ($DryRun) {
    Write-Host "[Preset] amd-single-rx6800-dflash2 (env=$($presetEnv.Count), HIP_VISIBLE_DEVICES=$HipVisibleDevices, DraftCap=$DraftCap, Spec=$Spec)"
    Write-Host "[Cmd] $StrataExe $($cliArgs -join ' ')"
    exit 0
}

$reqPaths = @($StrataExe, $PackDir, $NativeGguf, $PleGguf, $ExpertProfile, $DraftModel)
if ($DraftVocab) { $reqPaths += $DraftVocab }
foreach ($reqPath in $reqPaths) {
    if (-not (Test-Path -LiteralPath $reqPath)) {
        Write-Error "Missing required path: $reqPath (pass explicit path parameter or run -DryRun)"
        exit 1
    }
}

& $StrataExe @cliArgs
exit $LASTEXITCODE
