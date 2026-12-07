<#
.SYNOPSIS
  Strata-SpecPipe v0.1.0-alpha preset: Heterogeneous AMD Wave 4.11b Part 3 Balanced Mean (72k_code_envi).
.DESCRIPTION
  Verified lossless on Windows 11 dual non-P2P Radeon Pro VII (gfx906) + RX 6800 (gfx1030):
    - Highest balanced 4-prompt mean: 157.88 avg / 158.35 best tok/s (4/4 lossless)
    - code: 163.79 avg / 163.98 best tok/s | tech: 175.41 avg / 176.36 best tok/s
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
