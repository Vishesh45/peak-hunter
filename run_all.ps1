# Peak Hunter: rebuild everything from the raw files, then check it.
# Run from the VS Code terminal (PowerShell), inside the peak-hunter folder:
#     powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# It does NOT download anything: the raw data is already in data\raw.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$env:PYTHONUTF8 = "1"
Set-Location $PSScriptRoot

$steps = @(
  @("Step 3-4  Clean and join (build tables)", "-m", "peakhunter.build"),
  @("Step 5    Check against the IESO's answers", "-m", "peakhunter.truth"),
  @("Step 6a   Dollar values", "-m", "peakhunter.economics"),
  @("Step 6b   Model and shutdown rules (slowest)", "-m", "peakhunter.pipeline"),
  @("Step 6c   Statistics", "-m", "peakhunter.inference"),
  @("Step 6d   Emissions side-analysis", "-m", "peakhunter.emissions"),
  @("Step 7    Charts", "-m", "peakhunter.report"),
  @("Step 7    Dashboard", "scripts\build_dashboard.py"),
  @("Check     Every number in the docs", "scripts\verify_claims.py"),
  @("Check     Unit tests", "-m", "pytest", "tests", "-q")
)
foreach ($s in $steps) {
  Write-Host ""
  Write-Host "=== $($s[0]) ===" -ForegroundColor Cyan
  $args2 = $s[1..($s.Length - 1)]
  python @args2
  if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED at: $($s[0]). Copy the red text above and send it to Claude." -ForegroundColor Red; exit 1 }
}
Write-Host ""
Write-Host "ALL DONE. Expected: 'all claims verified' and '25 passed' above." -ForegroundColor Green
