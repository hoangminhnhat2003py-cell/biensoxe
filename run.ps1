param(
    [ValidateSet('install', 'setup', 'prepare', 'train', 'train-car', 'tune', 'optimize', 'e1', 'e2', 'e3', 'e4', 'e5', 'all', 'app')]
    [string]$Action = 'app'
)
# Lệnh tiện dụng cho dự án. Ví dụ:  .\run.ps1 install ; .\run.ps1 setup ; .\run.ps1 all ; .\run.ps1 app
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'

function Invoke-Py([string]$script, [string[]]$extra = @()) {
    & $py (Join-Path $root $script) @extra
    if ($LASTEXITCODE -ne 0) { throw "Lỗi khi chạy $script" }
}

Push-Location -LiteralPath $root
try {
    switch ($Action) {
        'install' {
            # Cần uv (https://docs.astral.sh/uv/) hoặc Python 3.12 có sẵn.
            if (Get-Command uv -ErrorAction SilentlyContinue) {
                uv venv --python 3.12 .venv
                uv pip install --python $py -r requirements.txt
            } else {
                python -m venv .venv
                & $py -m pip install -r requirements.txt
            }
        }
        'prepare' { Invoke-Py 'scripts\prepare_data.py' }
        'train'   { Invoke-Py 'scripts\train_classifier.py'; Invoke-Py 'scripts\train_classifier.py' @('--robust') }
        'train-car' { Invoke-Py 'scripts\train_vehicle_classifier.py' }
        'tune'    { Invoke-Py 'scripts\tune_dev.py'; Invoke-Py 'scripts\tune_dev_v2.py' }
        'optimize' { Invoke-Py 'scripts\optimize_dev.py' }
        'setup'   { Invoke-Py 'scripts\prepare_data.py'; Invoke-Py 'scripts\train_classifier.py'; Invoke-Py 'scripts\train_classifier.py' @('--robust') }
        'e1'      { Invoke-Py 'scripts\e1_challenge.py' }
        'e2'      { Invoke-Py 'scripts\e2_params.py' }
        'e3'      { Invoke-Py 'scripts\e3_ablation.py' }
        'e4'      { Invoke-Py 'scripts\e4_breakpoint.py' }
        'e5'      { Invoke-Py 'scripts\e5_dieu_kien_kho.py' }
        'all'     { foreach ($s in 'e1_challenge', 'e2_params', 'e3_ablation', 'e4_breakpoint', 'e5_dieu_kien_kho') { Invoke-Py "scripts\$s.py" } }
        'app'     { & (Join-Path $root '.venv\Scripts\streamlit.exe') run (Join-Path $root 'app.py') }
    }
} finally {
    Pop-Location
}
