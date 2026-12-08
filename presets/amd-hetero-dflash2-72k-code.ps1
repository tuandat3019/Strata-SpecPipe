<#
.SYNOPSIS
  Strata-SpecPipe Wave 5.0 preset wrapper: Heterogeneous AMD Balanced Vocab (`72k_code_envi`).
.DESCRIPTION
  Forwards all Wave 5.0 Coherent Champion environment flags to `amd-hetero-dflash2-64k.ps1`
  with `draft_vocab_72k_code_envi.bin` instead of `draft_vocab_64k_clean_envi.bin`.
  (Wave 4.11b reference with `72k_code_envi` at 130 W / Stock 190 W: 157.88 / 161.37 4-prompt mean.)
#>
[CmdletBinding()]
param(
    [string]$StrataExe = ".\strata.exe",
    [string]$PackDir = ".\pack-trunk40",
    [string]$NativeGguf = ".\qwen4-heretic-trunk40.gguf",
    [string]$PleGguf = ".\Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
    [string]$ExpertProfile = ".\expert-profile.bin",
    [string]$DraftModel = ".\qwen4-dflash2-q4_0.df2p",
    [string]$DraftVocab = ".\draft_vocab_72k_code_envi.bin",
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

$fwd = @{}
foreach ($k in $PSBoundParameters.Keys) {
    $fwd[$k] = $PSBoundParameters[$k]
}
if (-not $fwd.ContainsKey("DraftVocab")) {
    $fwd["DraftVocab"] = $DraftVocab
}

& "$PSScriptRoot\amd-hetero-dflash2-64k.ps1" @fwd
exit $LASTEXITCODE
