<#
.SYNOPSIS
  Strata-SpecPipe Wave 5.0 Coherent Champion preset: Heterogeneous AMD (`64k_clean_envi`).
.DESCRIPTION
  Verified lossless on Windows 11 dual non-P2P Radeon Pro VII (gfx906) + RX 6800 (gfx1030)
  with Qwen4-35B-A3B-Heretic (Q4_K_M / trunk40 / q4_lite, K=22, Stage-0 DFlash2 split-pipe, 130 W SPPT cap):
    - Wave 5.0 Coherent 4-prompt mean (tech/code/long/viet): 160.44 avg / 160.92 med / 161.33 best tok/s (4/4 MATCH, 0 WDDM timeouts)
    - Wave 5.0 Showdown 4-prompt mean: 161.99 avg / 162.84 best tok/s (4/4 MATCH)
    - tech: 172.53 avg / 177.11 cert10 peak | code: 167.67 | long: 153.23 | viet: 148.32 tok/s
    - Note: Wave 5.0 has not yet been re-benchmarked uncapped at Stock 190 W (v0.1.0-alpha 190 W ref: 181.79 tech / 161.37 4p).
#>
[CmdletBinding()]
param(
    [string]$StrataExe = ".\strata.exe",
    [string]$PackDir = ".\pack-trunk40",
    [string]$NativeGguf = ".\qwen4-heretic-trunk40.gguf",
    [string]$PleGguf = ".\Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
    [string]$ExpertProfile = ".\expert-profile.bin",
    [string]$DraftModel = ".\qwen4-dflash2-q4_0.df2p",
    [string]$DraftVocab = ".\draft_vocab_64k_clean_envi.bin",
    [int]$Cut = 22,
    [int]$PrimaryDevice = 1,
    [int]$SplitDevice = 0,
    [string]$HipVisibleDevices = "0,1",
    [string]$RocblasLibrary = "",
    [string]$HipSdkBin = "",
    [double]$DraftConf = 0.30,
    [int]$Spec = 8,
    [double]$SpecMinP = 0.10,
    [int]$SuffixDraft = 4,
    [int]$Prefill = 2048,
    [int]$MaxContext = 131072,
    [int]$VramReserveMib = 1000,
    [int]$PromptCache = 12,
    [int]$ConvCacheMib = 3072,
    [int]$ConvCacheSlots = 4,
    [int]$ConvCacheMinFreeMib = 768,
    [int]$AdaptSwaps = 8,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$presetEnv = [ordered]@{
    "STRATA_WDDM_BUDGET" = "0"
    "STRATA_RESIDENT_HEADROOM_GIB" = "2"
    "STRATA_RESIDENT_PIN" = "0"
    "STRATA_ROUTE_TAIL_SKIP" = "0"
    "STRATA_LOOKUP_MAX_T" = "0"
    "STRATA_HIP_PROMPT_F16" = "0"
    "STRATA_PRIMARY_DEVICE" = [string]$PrimaryDevice
    "STRATA_SPLIT_CPU_SHARE" = "0"
    "STRATA_PREFILL_CPU_SHARE" = "0"
    "STRATA_HEAD_Q4" = "0"
    "STRATA_GR_RDNA" = "0"
    "STRATA_ATTN_MERGE_V2" = "1"
    "STRATA_ATTN_V3" = "1"
    "STRATA_ATTN_LANECELL" = "0"
    "STRATA_QSA_ROWS" = "1"
    "STRATA_SCORES_HALVE" = "0"
    "STRATA_QSA_DPP" = "0"
    "STRATA_GFX906_ATTN_SWIZZLE" = "1"
    "STRATA_GFX906_TOPK_512" = "0"
    "STRATA_RDNA_Q6K" = "0"
    "STRATA_RDNA_KQ_ALL" = "1"
    "STRATA_RDNA_Q6K_NT" = "0"
    "STRATA_RDNA_Q6K_LDS" = "1"
    "STRATA_RDNA_PAIR" = "1"
    "STRATA_Q6_PACKED" = "0"
    "STRATA_ROUTER_WAVE" = "1"
    "STRATA_GFX906_EXP8" = "0"
    "STRATA_WAVE64_MMVQ" = "0"
    "STRATA_Q8_WAVE" = "0"
    "STRATA_MMVF_WAVE" = "1"
    "STRATA_WAVE_MMVQ" = "0"
    "STRATA_GU_SWIGLU" = "1"
    "STRATA_DOWN_512" = "1"
    "STRATA_GDN_AB_W64" = "0"
    "STRATA_GDN_OUT_NORM_128" = "1"
    "STRATA_VK_DPP" = "1"
    "STRATA_KV_PAIR" = "0"
    "STRATA_SH_Q8_REUSE" = "1"
    "STRATA_DF_PLE" = "1"
    "STRATA_NORM_ROPE" = "1"
    "STRATA_FUSE_CONVAB" = "1"
    "STRATA_VHEAD_BITPLANE" = "0"
    "STRATA_MTP_Q4_EXPERTS" = "1"
    "STRATA_HC_Q8" = "0"
    "STRATA_PIPELINE_HIT_MIN" = "0.12"
    "STRATA_WDDM_FLUSH_US" = "1000"
    "STRATA_STAGE0_FLAG_DONE" = "1"
    "STRATA_HANDOFF_VEC4" = "1"
    "STRATA_SPLIT_OVERLAP" = "1"
    "STRATA_TSUM" = "1"
    "STRATA_B6_MMVQ_ROWS" = "1"
    "STRATA_GDN_SPLIT" = "1"
    "STRATA_LFUSE" = "1"
    "STRATA_QFUSE" = "1"
    "STRATA_VERIFY_QDEDUP" = "1"
    "STRATA_GR_NORM_FAST" = "1"
    "STRATA_PLE_BATCH" = "1"
    "STRATA_SMALL_UNR" = "3"
    "STRATA_DF2_TOPK_SINGLE" = "0"
    "STRATA_DF2_ATTN_FP16" = "1"
    "STRATA_DF2_TAP_DEV" = "0"
    "STRATA_DF2_HEAD_RDNA" = "1"
    "STRATA_DF2_Q8_HIP_AUTO" = "1"
    "STRATA_DF2_RING_LOG" = "0"
    "STRATA_ROUTER_WAVE_EXACT58" = "1"
    "STRATA_MMVF_WAVE_EXACT58" = "1"
    "STRATA_ROUTER_WAVE_TSUM" = "1"
    "STRATA_ROUTER_WAVE_RPB1_MAX" = "512"
    "STRATA_ROUTER_WAVE_MIN_NOUT" = "1"
    "STRATA_GFX906_ATTN_PRE75_NC4" = "1"
    "STRATA_VK_RAP_M8_W64" = "1"
    "STRATA_RDNA_Q6K_EXACT" = "0"
    "STRATA_MMVQ_RDNA2_IL" = "2"
    "STRATA_GR_HIOCC" = "0"
    "STRATA_HIP_EXP8_ALL" = "0"
    "STRATA_W64_EXACT_MMVQ" = "0"
    "STRATA_MOE_HITS_VEC4" = "1"
    "STRATA_Q40_SPLIT" = "1"
    "STRATA_MOE_Q4LITE_HIP" = "0"
    "STRATA_MOE_SH9" = "0"
    "STRATA_GDN_W1" = "1"
    "STRATA_HEAD_FUSED_ARGMAX" = "1"
    "STRATA_DF2_ATTN_CHUNK32" = "1"
    "STRATA_DF2_CONV_FAST" = "1"
    "STRATA_DF2_GEMM_LDS" = "1"
    "STRATA_DF2_HEAD_Q4K" = "1"
    "STRATA_DF2_SPLIT_CONT" = "1"
    "STRATA_DF2_ADAPT_CAP" = "1"
    "STRATA_DF2_TAP_ASYNC" = "1"
    "STRATA_DF2_SPLIT_EV_MODE" = "2"
    "STRATA_DF2_CONT_REUSE" = "0"
    "STRATA_GR_EXACT_V2" = "1"
    "STRATA_GR_EXACT_PERSIST" = "0"
    "STRATA_MOE_EXACT_OPT" = "0"
    "STRATA_MOE_EXACT_SH9" = "0"
    "STRATA_HEAD_W64_COAL" = "0"
    "STRATA_HEAD_W64_NT" = "0"
    "STRATA_GDN_FUSE_NORM" = "0"
    "STRATA_ROUTER_TOPK_FAST" = "1"
    "STRATA_ROUTER_W64_RPB2" = "0"
    "STRATA_GFX906_PRE75_FIRST" = "0"
    "STRATA_PLE_FUSE4" = "1"
    "STRATA_DF2_Q4_FAST" = "1"
    "STRATA_DF2_FUSE_OPS" = "0"
    "STRATA_DF2_HEAD_FUSED_TOPK" = "1"
    "STRATA_DF2_ATTN_V2" = "1"
    "STRATA_DF2_FORK" = "0"
    "STRATA_GDN_PAIR_QKVZ" = "1"
    "STRATA_PROF_ALLOW_SH9" = "0"
    "STRATA_DF2_EARLY_L36" = "0"
    "STRATA_DF2_CAL_ISO" = "1"
    "STRATA_ASYNC_L1_COMMIT_FLUSH" = "0"
    "STRATA_PRESTAGE_AFTER_A" = "0"
    "STRATA_DF2_EAGER_T1" = "1"
    "STRATA_POLICY_SPEC_SEP" = "0"
    "STRATA_PIPELINE_SNAP_OVERLAP" = "0"
    "STRATA_DF2_LOOKUP_SKIP" = "0"
    "STRATA_DF2_PRIO" = "1"
    "STRATA_ONE_TOKEN_COMMIT" = "1"
    "STRATA_HEAD_MIX_MULTI" = "1"
    "STRATA_MMVF_ROWS" = "0"
    "STRATA_DF2_SPLIT_PIPE" = "1"
    "STRATA_DF2_EAGER_CTX" = "0"
    "STRATA_OSP_PREFIX_BRANCH" = "1"
    "STRATA_DF2_STAGE" = "first"
    "STRATA_DF2_SPLIT_CAP" = "6"
    "STRATA_DF2_SPLIT_B_CAP" = "6"
    "STRATA_DF2_SPLIT_B_CONF" = "0.45"
    "STRATA_DF2_PIPE_HIT_MIN" = "0.12"
    "STRATA_MOE_SH9_EXACT" = "1"
    "STRATA_Q6K_REPACK_W64" = "1"
    "STRATA_Q4K_REPACK_W64" = "1"
    "STRATA_MOE_RDNA2_OPT" = "1"
    "STRATA_RDNA_Q4K_EXACT_LDS" = "1"
    "STRATA_ROUTER_FUSED_PLAN" = "1"
    "STRATA_PLE_FUSE_V2" = "0"
    "STRATA_DF2_Q4_REPACK" = "1"
    "STRATA_DF2_HEAD_REPACK" = "1"
    "STRATA_DF2_FUSE_OPS_V2" = "0"
    "STRATA_DF2_CTX_FUSE" = "1"
    "STRATA_DF2_ATTN_V3" = "0"
    "STRATA_DF2_EAGER_TX" = "1"
    "STRATA_GFX906_ATTN_REDUCE12" = "1"
    "STRATA_SIDE_MIXER" = "0"
    "STRATA_SH_STREAM" = "0"
    "STRATA_EMBED_VRAM" = "1"
    "STRATA_VERIFY_EARLY_PLE_FLAG" = "3"
    "STRATA_COPY_HIP_PRIO" = "0"
    "STRATA_TAP_CS_HIP_PRIO" = "0"
    "STRATA_SNAP_NO_FLUSH" = "0"
    "STRATA_OSP_MAPPED_R" = "0"
    "STRATA_HEAD_ARGMAX_GRID" = "480"
    "STRATA_EXPERT_REPACK_W64" = "1"
    "STRATA_EXPERT_REPACK_W32" = "1"
    "STRATA_RDNA_Q4K_ADAPT_R" = "0"
    "STRATA_RDNA_Q6K_REPACK" = "0"
    "STRATA_ROUTER_FUSED_V2" = "0"
    "STRATA_GDN_STEP_V2" = "0"
    "STRATA_DF2_HEAD_REPACK_V2" = "1"
    "STRATA_DF2_Q4_REPACK_V2" = "0"
    "STRATA_DF2_FUSE_OPS_V3" = "0"
    "STRATA_DF2_ATTN_V4" = "0"
    "STRATA_DF2_CTX_GRAPH" = "0"
    "STRATA_OSP_LAUNCH_ORDER_V2" = "0"
    "STRATA_OSP_REWALK_FIX" = "0"
    "STRATA_DF2_RW_MIN_P" = "0.40"
    "STRATA_DF2_BT_LOOKAHEAD" = "0"
    "STRATA_DF2_HIT_MIN_FRESH" = "-1.0"
    "STRATA_OSP_BONUS_UNDO_SKIP" = "1"
    "STRATA_OSP_EARLY_ABORT" = "0"
    "STRATA_GR_FAST" = "0"
    "STRATA_EXPERT_REPACK_W32_NT" = "1"
    "STRATA_GR_EXACT_PERSIST_W64" = "0"
    "STRATA_GR_EXACT_PERSIST_W32" = "0"
    "STRATA_W64_HEAD_V2" = "1"
    "STRATA_W64_MMVQ_V2" = "1"
    "STRATA_RDNA_MMVQ_V2" = "0"
    "STRATA_RDNA_DENSE_SLC" = "0"
    "STRATA_GDN_COMMIT_BATCH" = "1"
    "STRATA_GDN_STEP_V3" = "0"
    "STRATA_ROUTER_FUSED_V3" = "1"
    "STRATA_QSA_ATTN_V3" = "1"
    "STRATA_PLE_FUSE_V3" = "0"
    "STRATA_DF2_Q4_REPACK_V3" = "0"
    "STRATA_DF2_FUSE_OPS_V4" = "0"
    "STRATA_DF2_HEAD_REPACK_V3" = "0"
    "STRATA_DF2_ATTN_V4_F16KV" = "0"
    "STRATA_DF2_HSEL_DBUF" = "0"
    "STRATA_OSP_COHERENT_SYNC" = "0"
    "STRATA_DF2_STAGE0_PRIO0" = "0"
    "STRATA_QSA_PAIR_PROJ" = "0"
    "STRATA_W64_HEAD_V3" = "0"
    "STRATA_HC_V6" = "0"
    "STRATA_HC_V6_FUSE_NORM" = "0"
    "STRATA_RDNA_DENSE_REPACK_W32" = "2"
    "STRATA_RDNA_DENSE_REPACK_W32_NT" = "1"
    "STRATA_EXPERT_REPACK_W64_V2" = "1"
    "STRATA_EXPERT_REPACK_W32_V2" = "0"
    "STRATA_GDN_STEP_V3_W64" = "1"
    "STRATA_GDN_STEP_V3_W32" = "1"
    "STRATA_GDN_AB_64BLK" = "0"
    "STRATA_GDN_CONVAB_1D" = "0"
    "STRATA_ROUTER_W64_V4" = "0"
    "STRATA_ROUTER_W32_64CTA" = "0"
    "STRATA_COHERENT_SPIN_BACKOFF" = "1"
    "STRATA_VK_SELFTEST" = "0"
    "STRATA_DF2_CONV_1LAUNCH" = "0"
    "STRATA_DF2_TAIL_FUSE" = "0"
    "STRATA_DF2_ATTN_V5_F16KV" = "1"
    "STRATA_DF2_Q4_REPACK_V4" = "0"
    "STRATA_DF2_SWIGLU_FUSE_V5" = "0"
    "STRATA_DF2_CPU_REWALK" = "0"
    "STRATA_DF2_TAP_WT" = "1"
    "STRATA_GDN_BANK_FLIP" = "0"
    "STRATA_OSP_COHERENT_FLAGS" = "1"
    "STRATA_DF2_EAGER_TX_MIN_T" = "1"
    "STRATA_DF2_EV2_W411" = "0"
    "STRATA_DF2_LOWP_CAP2" = "1"
    "STRATA_HC_V7" = "0"
    "STRATA_HC_V7_FUSE_NORM" = "0"
    "STRATA_ROUTER_W32_V4" = "1"
    "STRATA_DF2_FULL_LSE" = "1"
    "STRATA_DF2_LOWP_CAP3_THRESH" = "0.40"
    "STRATA_DF2_CAL_W" = "0"
    "STRATA_OSP_ALT_ROOTS" = "1"
    "STRATA_OSP_ALT_MAX_P1" = "0.45"
    "STRATA_OSP_ALT_MIN_P" = "0.14"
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
    "--vram-reserve-mib", "$VramReserveMib",
    "--lookup-max-t", "0",
    "--prefill", "$Prefill",
    "--max-context", "$MaxContext",
    "--kv", "int8",
    "--prompt-cache", "$PromptCache",
    "--prompt-cache-tail",
    "--conversation-cache-mib", "$ConvCacheMib",
    "--conversation-cache-slots", "$ConvCacheSlots",
    "--conversation-cache-min-free-mib", "$ConvCacheMinFreeMib",
    "--adapt-swaps", "$AdaptSwaps",
    "--host-core", "last",
    "--short-read", "0",
    "--mtp-draft-vocab", $DraftVocab,
    "--layer-split", "$Cut",
    "--pipeline-windows", "2",
    "--draft", "dflash2",
    "--draft-model", $DraftModel,
    "--draft-tap", "block-input",
    "--draft-fallback", "none",
    "--draft-cap", "8",
    "--spec", "$Spec",
    "--spec-min-p", ("{0:0.00}" -f $SpecMinP),
    "--draft-conf", ("{0:0.00}" -f $DraftConf),
    "--suffix-draft", "$SuffixDraft",
    "--lookup-chain", "0",
    "--split-device", "$SplitDevice"
) + $ExtraArgs

if ($DryRun) {
    Write-Host "[Preset] amd-hetero-dflash2 (env=$($presetEnv.Count), HIP_VISIBLE_DEVICES=$HipVisibleDevices, STRATA_PRIMARY_DEVICE=$PrimaryDevice, Cut=$Cut)"
    Write-Host "[Cmd] $StrataExe $($cliArgs -join ' ')"
    exit 0
}

foreach ($reqPath in @($StrataExe, $PackDir, $NativeGguf, $PleGguf, $ExpertProfile, $DraftModel, $DraftVocab)) {
    if (-not (Test-Path -LiteralPath $reqPath)) {
        Write-Error "Missing required path: $reqPath (pass explicit path parameter or run -DryRun)"
        exit 1
    }
}

& $StrataExe @cliArgs
exit $LASTEXITCODE
