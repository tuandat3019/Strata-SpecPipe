<#
.SYNOPSIS
  Strata-SpecPipe preset: Overlapped Speculative Pipeline (--spec-pipe) with MTP drafter.
.DESCRIPTION
  Simple launcher using Strata-SpecPipe's built-in `--spec-pipe` / `--pipeline-windows 2` OSP path
  with Wave 5.0 Coherent Hand-off (`STRATA_OSP_COHERENT_FLAGS=1`, `STRATA_COHERENT_SPIN_BACKOFF=1`)
  and Stage-0 MTP (`STRATA_MTP_STAGE0=1`, avoiding `MI50` 16 GB VRAM OOM at K=22). Default Cut=22
  with PrimaryDevice=1 targets RX 6800 gfx1030 (Stage 0) -> MI50 gfx906 (Stage 1), measured at
  142.515 tok/s (+11.35% over host-synced 127.993 tok/s, 3/3 MATCH, 0/0 blobs, 0 timeouts).
#>
[CmdletBinding()]
param(
    [string]$StrataExe = ".\strata.exe",
    [string]$PackDir = ".\pack-trunk40",
    [string]$NativeGguf = ".\qwen4-heretic-trunk40.gguf",
    [string]$PleGguf = ".\Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
    [string]$ExpertProfile = ".\expert-profile.bin",
    [string]$MtpDir = ".\mtp-rt-iq4nl",
    [ValidateSet("all", "head", "none")]
    [string]$MtpQ4 = "head",
    [string]$DraftVocab = ".\draft_vocab_64k_clean_envi.bin",
    [int]$Cut = 22,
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
$env:STRATA_MTP_STAGE0 = "1"
$env:STRATA_OSP_COHERENT_FLAGS = "1"
$env:STRATA_COHERENT_SPIN_BACKOFF = "1"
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
