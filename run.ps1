param(
    [switch]$Fresh
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

$venv = Join-Path $root ".venv"
$python = Join-Path $venv "Scripts\python.exe"
if ($Fresh -and (Test-Path -LiteralPath $venv)) {
    Remove-Item -LiteralPath $venv -Recurse -Force
}
if (-not (Test-Path -LiteralPath $python)) {
    & py -3.13 -m venv $venv
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the Python 3.13 virtual environment."
    }
}

& $python -m pip install -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Pinned dependency installation failed."
}

$generatedFiles = @(
    "forecasts.csv",
    "hourly_forecast.csv",
    "reports\insights_report.pdf",
    "reports\technical_report.pdf",
    "results\analysis_summary.json",
    "results\model_metrics.csv",
    "results\backtest_folds.csv",
    "results\backtest_predictions.csv",
    "results\early_december_backtest.csv",
    "results\early_december_model_metrics.csv",
    "results\early_december_by_year.csv",
    "results\early_december_actuals.csv",
    "results\holiday_backtest_metrics.csv",
    "results\hourly_backtest_predictions.csv",
    "results\hourly_backtest_metrics.csv"
)
foreach ($relativePath in $generatedFiles) {
    $path = Join-Path $root $relativePath
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        Remove-Item -LiteralPath $path -Force
    }
}

& $python (Join-Path $root "src\forecast_project.py")
if ($LASTEXITCODE -ne 0) {
    throw "Forecast pipeline failed."
}
