# Activate SysHackAI environment with ALL caches pinned to E:\ to protect C:\ (low free space)
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CacheRoot = Join-Path $ProjectRoot ".cache"

$env:SYSHACK_ROOT = $ProjectRoot
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:XDG_CACHE_HOME = Join-Path $CacheRoot "xdg"
$env:TRITON_CACHE_DIR = Join-Path $CacheRoot "triton"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:TMP = Join-Path $CacheRoot "tmp"

@($env:PIP_CACHE_DIR, $env:HF_HOME, $env:TORCH_HOME, $env:XDG_CACHE_HOME, $env:TRITON_CACHE_DIR, $env:TEMP) | ForEach-Object {
    if (-not (Test-Path $_)) { New-Item -ItemType Directory -Path $_ -Force | Out-Null }
}

$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $VenvActivate) {
    . $VenvActivate
    Write-Host "[SysHackAI] Activated venv: $ProjectRoot\.venv" -ForegroundColor Green
} else {
    Write-Host "[SysHackAI] Caches pinned to $CacheRoot (no .venv yet — create with: python -m venv $ProjectRoot\.venv)" -ForegroundColor Yellow
}
