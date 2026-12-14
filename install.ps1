# ============================================================
# 微课/录课修音环境 - 一键安装 (Windows PowerShell)
# 用法:  powershell -ExecutionPolicy Bypass -File .\install.ps1
# ============================================================

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Write-Host "`n[1/6] 检查 Python 3.11 ..." -ForegroundColor Cyan
$py = (Get-Command py -ErrorAction SilentlyContinue).Source
if (-not $py) {
    Write-Host "未找到 py 启动器，请先安装 Python 3.11" -ForegroundColor Red
    exit 1
}
$version = & py -3.11 --version
Write-Host "      $version"

Write-Host "`n[2/6] 创建虚拟环境 ..." -ForegroundColor Cyan
if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
    py -3.11 -m venv .venv
}
$venvPy = '.\.venv\Scripts\python.exe'
& $venvPy -m pip install --upgrade pip --quiet

Write-Host "`n[3/6] 安装 PyTorch (CUDA 12.4) ..." -ForegroundColor Cyan
& $venvPy -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

Write-Host "`n[4/6] 安装其余依赖 ..." -ForegroundColor Cyan
& $venvPy -m pip install -r requirements.txt
& $venvPy -m pip install clearvoice==0.1.2

Write-Host "`n[5/6] 下载模型权重 ..." -ForegroundColor Cyan
$modelDir = "models\whisper-large-v3"
if (-not (Test-Path "$modelDir\model.bin")) {
    New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
    & $venvPy tools\fetch_parallel.py `
        "https://modelscope.cn/models/keepitsimple/faster-whisper-large-v3/resolve/master/model.bin" `
        "$modelDir\model.bin" 8
    foreach ($f in @("config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json")) {
        curl.exe -sL --max-time 120 -o "$modelDir\$f" `
            "https://modelscope.cn/models/keepitsimple/faster-whisper-large-v3/resolve/master/$f"
    }
}
Write-Host "      whisper-large-v3 就绪"

Write-Host "`n[6/6] 环境自检 ..." -ForegroundColor Cyan
& $venvPy src\verify_env.py

Write-Host "`n完成。激活环境:" -ForegroundColor Green
Write-Host "      .\.venv\Scripts\Activate.ps1"
