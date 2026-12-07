<#
.SYNOPSIS
  Strata-SpecPipe preset: Overlapped Speculative Pipeline (--spec-pipe) with MTP drafter.
.DESCRIPTION
  Simple launcher using Strata-SpecPipe's built-in --spec-pipe CLI flag (enables
  2-parity GPU-flag hand-off, AsyncL1, high-priority stage streams, non-P2P bounce,
  lazy chain, and T=1 self-commit). Default Cut=24 with PrimaryDevice=1 targets
  gfx1030 (Stage 0) -> gfx906 (Stage 1); use Cut=17 PrimaryDevice=0 for gfx906 -> gfx1030.
#>
[CmdletBinding()]
param(
    [string]$StrataExe = ".\strata.exe",
    [string]$PackDir = ".\pack-trunk40",
    [string]$NativeGguf = ".\qwen4-heretic-trunk40.gguf",
    [string]$PleGguf = ".\Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
    [string]$ExpertProfile = ".\expert-profile.bin",
    [string]$MtpDir = ".\mtp-rt-iq4nl",
    [ValidateSet("all", "none")]
    [string]$MtpQ4 = "all",
    [string]$DraftVocab = ".\draft_vocab_96k_envi.bin",
    [int]$Cut = 24,
    [int]$PrimaryDevice = 1,
    [int]$SplitDevice = 0,
    [string]$HipVisibleDevices = "0,1",
    [string]$RocblasLibrary = "",
    [string]$HipSdkBin = "",
    [int]$Spec = 2,
    [double]$SpecMinP = 0.50,
    [int]$MaxContext = 131072,
    [int]$VramReserveMib = 1000,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$env:STRATA_PRIMARY_DEVICE = "$PrimaryDevice"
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
    "--max-context", "$MaxContext",
    "--kv", "int8",
    "--host-core", "last",
    "--spec-pipe", "$Cut",
    "--split-device", "$SplitDevice",
    "--mtp", $MtpDir,
    "--mtp-q4", $MtpQ4,
    "--mtp-draft-vocab", $DraftVocab,
    "--spec", "$Spec",
    "--spec-min-p", ("{0:0.00}" -f $SpecMinP)
) + $ExtraArgs

if ($DryRun) {
    Write-Host "[Preset] amd-specpipe-mtp (HIP_VISIBLE_DEVICES=$HipVisibleDevices, STRATA_PRIMARY_DEVICE=$PrimaryDevice, Cut=$Cut, MtpQ4=$MtpQ4)"
    Write-Host "[Cmd] $StrataExe $($cliArgs -join ' ')"
    exit 0
}

foreach ($reqPath in @($StrataExe, $PackDir, $NativeGguf, $PleGguf, $ExpertProfile, $MtpDir, $DraftVocab)) {
    if (-not (Test-Path -LiteralPath $reqPath)) {
        Write-Error "Missing required path: $reqPath (pass explicit path parameter or run -DryRun)"
        exit 1
    }
}

& $StrataExe @cliArgs
exit $LASTEXITCODE
