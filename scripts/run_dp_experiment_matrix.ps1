param(
    [int]$Rounds = 5,
    [int]$NumSupernodes = 10,
    [int]$RayInitCpus = 2,
    [double]$DPClippingNorm = 1.0,
    [int]$DPSeed = 42,
    [double[]]$NoiseMultipliers = @(0.1, 0.25, 0.5)
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $ProjectRoot "scripts\run_federated_simulation.ps1"
$DPResultsRoot = Join-Path $ProjectRoot "results\differential_privacy"
$OfficialBackup = Join-Path $DPResultsRoot "official_non_dp_baseline"

if (-not (Test-Path -LiteralPath $Runner)) {
    throw "Federated runner not found: $Runner"
}

New-Item -ItemType Directory -Force -Path $DPResultsRoot | Out-Null
New-Item -ItemType Directory -Force -Path $OfficialBackup | Out-Null

function Prepare-ExperimentDirectory {
    param([string]$Label)

    $Destination = Join-Path $DPResultsRoot $Label

    if (Test-Path -LiteralPath $Destination) {
        Remove-Item -LiteralPath $Destination -Recurse -Force
    }

    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    return $Destination
}

function Invoke-FederatedRun {
    param(
        [bool]$DPEnabled,
        [double]$NoiseMultiplier,
        [string]$Label,
        [string]$ExperimentDirectory
    )

    Write-Host ""
    Write-Host ("=" * 78)
    Write-Host "RUNNING: $Label"
    Write-Host ("=" * 78)
    Write-Host "Rounds          : $Rounds"
    Write-Host "Clients         : $NumSupernodes"
    Write-Host "DP enabled      : $DPEnabled"
    Write-Host "Clipping norm   : $DPClippingNorm"
    Write-Host "Noise multiplier: $NoiseMultiplier"
    Write-Host "Seed            : $DPSeed"
    Write-Host "Output directory: $ExperimentDirectory"

    # Set the environment variables before invoking the runner.
    # The runner launches Flower from this same PowerShell process, so the
    # variables are inherited by the Python/Flower process.
    $env:ACC_RESULTS_DIR = $ExperimentDirectory
    $env:ACC_MODEL_PATH = Join-Path $ExperimentDirectory "federated_global_acc_dnn.keras"

    try {
        & $Runner `
            -Rounds $Rounds `
            -NumSupernodes $NumSupernodes `
            -RayInitCpus $RayInitCpus `
            -DPEnabled $DPEnabled `
            -DPClippingNorm $DPClippingNorm `
            -DPNoiseMultiplier $NoiseMultiplier `
            -DPSeed $DPSeed `
            -NoStream

        $RunnerExitCode = $LASTEXITCODE

        if ($RunnerExitCode -ne 0) {
            throw "Federated run failed for $Label with exit code $RunnerExitCode."
        }
    }
    finally {
        Remove-Item Env:ACC_RESULTS_DIR -ErrorAction SilentlyContinue
        Remove-Item Env:ACC_MODEL_PATH -ErrorAction SilentlyContinue
    }

    $MetricsFile = Join-Path $ExperimentDirectory "round_metrics.csv"
    $MetadataFile = Join-Path $ExperimentDirectory "final_metrics.json"
    $ModelFile = Join-Path $ExperimentDirectory "federated_global_acc_dnn.keras"

    if (-not (Test-Path -LiteralPath $MetricsFile)) {
        throw "ISOLATION CHECK FAILED: round_metrics.csv missing from $ExperimentDirectory"
    }

    if (-not (Test-Path -LiteralPath $MetadataFile)) {
        throw "ISOLATION CHECK FAILED: final_metrics.json missing from $ExperimentDirectory"
    }

    if (-not (Test-Path -LiteralPath $ModelFile)) {
        throw "ISOLATION CHECK FAILED: federated_global_acc_dnn.keras missing from $ExperimentDirectory"
    }

    # Ensure this experiment has the expected number of evaluation records:
    # round 0 plus one record per training round.
    $Rows = @(Import-Csv -LiteralPath $MetricsFile)
    $ExpectedRows = $Rounds + 1

    if ($Rows.Count -ne $ExpectedRows) {
        throw "VALIDATION FAILED for $Label : expected $ExpectedRows round-metric rows, found $($Rows.Count)."
    }

    Write-Host "[MATRIX] PASS: isolated artifacts verified for $Label"
    Write-Host "          Metrics : $MetricsFile"
    Write-Host "          Metadata: $MetadataFile"
    Write-Host "          Model   : $ModelFile"
    Write-Host "          Rows    : $($Rows.Count)"
}

function Backup-OfficialBaseline {
    param([string]$BaselineDirectory)

    if (Test-Path -LiteralPath $OfficialBackup) {
        Get-ChildItem -LiteralPath $OfficialBackup -Force |
            Remove-Item -Recurse -Force
    }

    New-Item -ItemType Directory -Force -Path $OfficialBackup | Out-Null

    Get-ChildItem -LiteralPath $BaselineDirectory -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName `
            -Destination (Join-Path $OfficialBackup $_.Name) `
            -Force
    }

    Write-Host "[MATRIX] Official baseline backup created:"
    Write-Host "         $OfficialBackup"
}

# STEP 1: Official 5-round non-DP baseline
$BaselineDir = Prepare-ExperimentDirectory -Label "no_dp"

Invoke-FederatedRun `
    -DPEnabled $false `
    -NoiseMultiplier 0.0 `
    -Label "OFFICIAL 5-ROUND NON-DP BASELINE" `
    -ExperimentDirectory $BaselineDir

Backup-OfficialBaseline -BaselineDirectory $BaselineDir

# STEP 2: DP experiments
foreach ($Noise in $NoiseMultipliers) {
    $NoiseString = $Noise.ToString(
        "0.##",
        [System.Globalization.CultureInfo]::InvariantCulture
    )

    $Label = "dp_{0}" -f ($NoiseString -replace "\.", "_")
    $Destination = Prepare-ExperimentDirectory -Label $Label

    Invoke-FederatedRun `
        -DPEnabled $true `
        -NoiseMultiplier $Noise `
        -Label "DP noise multiplier = $Noise" `
        -ExperimentDirectory $Destination
}

Write-Host ""
Write-Host ("=" * 78)
Write-Host "DP EXPERIMENT MATRIX COMPLETE"
Write-Host ("=" * 78)
Write-Host ""
Write-Host "Experiment directories:"
Get-ChildItem -LiteralPath $DPResultsRoot -Directory |
    Select-Object Name, FullName |
    Format-Table -AutoSize

Write-Host ""
Write-Host "Official non-DP backup:"
Write-Host $OfficialBackup
