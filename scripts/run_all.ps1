param(
    [int]$Samples = 8,
    [int]$RepairRetries = 3
)

$ErrorActionPreference = "Stop"
Set-Location E:\SysHackAI
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
. .\scripts\activate_env.ps1
$env:HF_HOME = "E:\HuggingFaceCache"

# Start live dashboard if port 8765 is not already open
$dashUp = Test-NetConnection -ComputerName 127.0.0.1 -Port 8765 -InformationLevel Quiet -WarningAction SilentlyContinue
if (-not $dashUp) {
    Write-Host "[Auto] Launching Live Dashboard at http://127.0.0.1:8765 ..."
    Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", "Set-Location E:\SysHackAI; . .\scripts\activate_env.ps1; python -m src.dashboard.server"
    Start-Sleep -Seconds 3
}

Write-Host "`n[Step 1/3] Running Open-Book Test (--use-rag)..."
python scripts\eval_coder_loop.py --hf-adapter .cache\lora_out\adapter --use-rag --output .cache\tuned.json --compare .cache\baseline.json
if ($LASTEXITCODE -ne 0) { throw "Step 1 failed" }

Write-Host "`n[Step 2/3] Generating More Verified Homework (repair-retries=$RepairRetries)..."
python scripts\make_candidates.py --base-url http://localhost:11434/v1 --model qwen2.5-coder:1.5b --samples $Samples --repair-retries $RepairRetries --output .cache\candidates.jsonl
if ($LASTEXITCODE -ne 0) { throw "make_candidates failed" }

python -m scripts.rest_em_loop --candidates .cache\candidates.jsonl --output .cache\sft_traces.jsonl --split train
if ($LASTEXITCODE -ne 0) { throw "rest_em_loop failed" }

Write-Host "`n[Step 2/3] Freeing RAM (stopping Ollama & Docker) for RTX 4050 training..."
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
cmd /c "ollama stop qwen2.5-coder:1.5b >nul 2>&1"
docker desktop stop
$ErrorActionPreference = $prevEap
Start-Sleep -Seconds 5

python scripts\train_qlora_sft.py --dataset .cache\sft_traces.jsonl --output .cache\lora_out
if ($LASTEXITCODE -ne 0) { throw "train_qlora_sft failed" }

Write-Host "`n[Step 2/3] Restarting Docker for Final Before-vs-After Score..."
docker desktop start
Start-Sleep -Seconds 25

python scripts\eval_coder_loop.py --hf-adapter .cache\lora_out\adapter --use-rag --output .cache\tuned.json --compare .cache\baseline.json
if ($LASTEXITCODE -ne 0) { throw "Final eval failed" }

Write-Host "`n[Step 3/3 Check] WSL2 Distros for Drone Simulator:"
wsl -l -v
Write-Host "`n[DONE] Paste the final output above so we can set up the Drone Simulator next!"
