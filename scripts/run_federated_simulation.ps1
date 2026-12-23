[CmdletBinding()]
param(
    [ValidateRange(1, 100)]
    [int]$Rounds = 5,

    [ValidateRange(1, 10)]
    [int]$NumSupernodes = 10,

    [ValidateRange(1, 10)]
    [int]$RayInitCpus = 2,

    # Kept for backwards compatibility. Flower's local-simulation CLI must be
    # streamed here so the script waits until the run actually finishes.
    [switch]$NoStream,

    # Differential Privacy configuration
    [bool]$DPEnabled = $false,

    [ValidateRange(0.0001, 100000)]
    [double]$DPClippingNorm = 1.0,

    [ValidateRange(0.0, 100.0)]
    [double]$DPNoiseMultiplier = 0.5,

    [int]$DPSeed = 42
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvRoot = "$HOME\major-project-venv"
$VenvScripts = Join-Path $VenvRoot "Scripts"
$Python = Join-Path $VenvScripts "python.exe"
$Flwr = Join-Path $VenvScripts "flwr.exe"

foreach ($path in @($Python, $Flwr)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required venv executable is missing: $path"
    }
}

$GlobalPythonScripts = "$HOME\AppData\Local\Programs\Python\Python313\Scripts"

$remainingPath = $env:Path -split ';' |
    Where-Object {
        $_ -and $_.TrimEnd('\') -ne $GlobalPythonScripts
    }

$env:Path = "$VenvScripts;" + ($remainingPath -join ';')
$env:VIRTUAL_ENV = $VenvRoot
$env:ACC_PROJECT_ROOT = $ProjectRoot

$env:FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION = "1"
$env:RAY_ENABLE_UV_RUN_RUNTIME_ENV = "0"

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$env:TF_CPP_MIN_LOG_LEVEL = "2"
$env:TF_NUM_INTRAOP_THREADS = "1"
$env:TF_NUM_INTEROP_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

function Stop-ManagedLocalFlowerRuntime {
    $listener = Get-NetTCPConnection -State Listen -LocalPort 39093 `
        -ErrorAction SilentlyContinue | Select-Object -First 1

    if (-not $listener) {
        return
    }

    $allProcesses = @(Get-CimInstance Win32_Process)

    $owner = $allProcesses | Where-Object {
        $_.ProcessId -eq $listener.OwningProcess
    }

    if (-not $owner -or $owner.CommandLine -notmatch "flower-superlink") {
        throw (
            "Port 39093 is in use by a process other than Flower's managed " +
            "local SuperLink. Refusing to stop it."
        )
    }

    $processIds = [System.Collections.Generic.HashSet[int]]::new()
    [void]$processIds.Add([int]$owner.ProcessId)

    $changed = $true

    while ($changed) {
        $changed = $false

        foreach ($process in $allProcesses) {
            if (
                $processIds.Contains([int]$process.ParentProcessId) -and
                $processIds.Add([int]$process.ProcessId)
            ) {
                $changed = $true
            }
        }
    }

    Write-Host "Stopping stale managed local Flower runtime..."

    foreach ($processId in ($processIds | Sort-Object -Descending)) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    }

    Start-Sleep -Seconds 2
}

Stop-ManagedLocalFlowerRuntime

& $Python -c "import sys, flwr; print(sys.executable); print(flwr.__version__)"

if ($LASTEXITCODE -ne 0) {
    throw "The configured Flower venv failed its import check."
}

$DPEnabledValue = $DPEnabled.ToString().ToLower()

Write-Host ""
Write-Host "========================================"
Write-Host " Federated ACC Simulation Configuration"
Write-Host "========================================"
Write-Host "Rounds:                 $Rounds"
Write-Host "Clients:                $NumSupernodes"
Write-Host "Ray initialization CPUs:$RayInitCpus"
Write-Host "DP enabled:             $DPEnabledValue"
Write-Host "DP clipping norm:       $DPClippingNorm"
Write-Host "DP noise multiplier:    $DPNoiseMultiplier"
Write-Host "DP seed:                $DPSeed"
Write-Host "========================================"
Write-Host ""

$runConfig = (
    "num-server-rounds=$Rounds " +
    "local-epochs=1 " +
    "batch-size=2048 " +
    "learning-rate=0.001 " +
    "expected-num-clients=$NumSupernodes " +
    "dp-enabled=$DPEnabledValue " +
    "dp-clipping-norm=$DPClippingNorm " +
    "dp-noise-multiplier=$DPNoiseMultiplier " +
    "dp-seed=$DPSeed"
)

$federationConfig = (
    "num-supernodes=$NumSupernodes " +
    "client-resources-num-cpus=1 " +
    "client-resources-num-gpus=0.0 " +
    "init-args-num-cpus=$RayInitCpus " +
    "init-args-log-to-driver=true"
)

Push-Location $ProjectRoot

try {
    $arguments = @(
        "run", ".",
        "local-simulation",
        "--run-config", $runConfig,
        "--federation-config", $federationConfig,
        "--stream"
    )

    Write-Host "[RUNNER] Starting Flower with --stream so PowerShell waits for completion."
    Write-Host "[RUNNER] Do not treat the run as complete until 'FEDERATED TRAINING COMPLETED' appears."
    Write-Host ""

    & $Flwr @arguments
    $flowerExitCode = $LASTEXITCODE

    if ($flowerExitCode -ne 0) {
        throw "Flower run failed or terminated with exit code $flowerExitCode."
    }

    Write-Host ""
    Write-Host "[RUNNER] Flower process completed successfully."

    # Confirm that the server actually produced fresh artifacts before returning.
    $ResultsDir = if ($env:ACC_RESULTS_DIR) {
        [System.IO.Path]::GetFullPath($env:ACC_RESULTS_DIR)
    } else {
        Join-Path $ProjectRoot "results\secure_federated"
    }

    $MetricsCsv = Join-Path $ResultsDir "round_metrics.csv"
    $MetricsJson = Join-Path $ResultsDir "final_metrics.json"

    if (-not (Test-Path $MetricsCsv)) {
        throw "Flower completed but round_metrics.csv was not produced: $MetricsCsv"
    }

    if (-not (Test-Path $MetricsJson)) {
        throw "Flower completed but final_metrics.json was not produced: $MetricsJson"
    }

    $Json = Get-Content $MetricsJson -Raw | ConvertFrom-Json

    # Validate that the reported client count matches what was requested.
    $ReportedClients = ($Json | Select-Object -ExpandProperty 'num_clients' -ErrorAction SilentlyContinue)
    if ($null -ne $ReportedClients -and [int]$ReportedClients -ne $NumSupernodes) {
        throw (
            "Artifact validation failed: requested $NumSupernodes clients, " +
            "but final_metrics.json reports $ReportedClients."
        )
    }

    Write-Host "[RUNNER] Fresh secure federated artifacts verified:"
    Write-Host "          $MetricsCsv"
    Write-Host "          $MetricsJson"
}
finally {
    Pop-Location
}

