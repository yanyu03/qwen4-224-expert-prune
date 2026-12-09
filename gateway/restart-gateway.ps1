# 只重启适配网关 8788，不动 llama-server 8099（省一次约 60s 的模型加载）
# 用法: pwsh -NoProfile -File C:\models\gemma4-e2b\restart-gateway.ps1 [-Context 262144]
param([int]$Context = 262144)
$ErrorActionPreference = 'Continue'
$root = 'C:\models\gemma4-e2b'
$py   = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"

$old = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
         Where-Object { $_.CommandLine -match 'dsh-gateway\.py' }
foreach ($p in $old) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 800

# 重启会覆盖 stack-gw.*，出事时唯一的现场就在这里 —— 先归档再覆盖，只留最近 4 份
$stamp = Get-Date -Format 'MMdd-HHmmss'
foreach ($n in 'stack-gw.err', 'stack-gw.log') {
  $src = Join-Path $root $n
  if (Test-Path -LiteralPath $src) {
    $dst = Join-Path $root ("arch-" + $stamp + "-" + $n)
    Copy-Item -LiteralPath $src -Destination $dst -Force -ErrorAction SilentlyContinue
  }
}
Get-ChildItem -LiteralPath $root -Filter 'arch-*-stack-gw.*' -ErrorAction SilentlyContinue |
  Sort-Object LastWriteTime -Descending | Select-Object -Skip 4 |
  Remove-Item -Force -ErrorAction SilentlyContinue

# 用于 WMI 派生，脱离 DSH 进程树；LOCAL_CTX 必须与 stack-status.json 的 context 一致
# 2026-12-08 预算治理：补全生产环境变量。此前只传 LOCAL_CTX，用本脚本重启会丢
# thinking / 泄压阈值 / KV 磁盘缓存等设置（网关默认 THINKING=0），与 local-ai.ps1 strata 档对齐。
$envSet = "`$env:LOCAL_CTX='$Context';" +
  "`$env:LOCAL_RELIEF_TAG='Qwen4';`$env:LOCAL_THINKING='1';`$env:LOCAL_AUTO_EFFORT='1';`$env:LOCAL_AUTO_COMPACT='1';" +
  "`$env:LOCAL_BM25_RECALL='1';`$env:LOCAL_SLIM_TOOLS='1';`$env:LOCAL_L2_LLM='0';" +
  "`$env:LOCAL_USAGE_DIR='C:\models\gemma4-e2b\Usage';`$env:LOCAL_FINOPS_TRACE='C:\models\gemma4-e2b\finops_trace.jsonl';" +
  "`$env:LOCAL_PRICE_IN='0.30';`$env:LOCAL_PRICE_CACHE='0.006';`$env:LOCAL_PRICE_OUT='1.20';" +
  "`$env:LOCAL_KV_DISK='1';`$env:LOCAL_KV_DIR='C:\Tools\strata\kv-cache';`$env:LOCAL_KV_MAX_GB='10';" +
  "`$env:LOCAL_L1='0.20';`$env:LOCAL_L2='0.26';`$env:LOCAL_L3='0.33';`$env:LOCAL_L3_HARD='0.65';" +
  "`$env:LOCAL_MASK_MIN='3000';`$env:LOCAL_MASK_HEAD='1800';`$env:LOCAL_MASK_TAIL='800';" +
  "`$env:LOCAL_MASK_MIN_READ='12000';`$env:LOCAL_MASK_HEAD_READ='8000';`$env:LOCAL_MASK_TAIL_READ='2400';"
$cmd = '"C:\Program Files\PowerShell\7\pwsh.exe" -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command ' +
       $envSet + " Start-Process -FilePath '$py' -ArgumentList '$root\dsh-gateway.py' -WindowStyle Hidden -RedirectStandardOutput '$root\stack-gw.log' -RedirectStandardError '$root\stack-gw.err'"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
if ($r.ReturnValue -ne 0) { throw "WMI 派生失败 ReturnValue=$($r.ReturnValue)" }

$ok = $false
for ($i = 0; $i -lt 40; $i++) {
  Start-Sleep -Milliseconds 500
  try { $m = Invoke-RestMethod 'http://127.0.0.1:8788/v1/models' -TimeoutSec 2; if ($m.data) { $ok = $true; break } } catch { }
}
if (-not $ok) { throw "网关未就绪，看 stack-gw.err" }

"gateway restarted: worker=$($r.ProcessId) ctx=$Context"
$s = Invoke-RestMethod 'http://127.0.0.1:8788/cache' -TimeoutSec 3
"sanitize: " + ($s.sanitize | ConvertTo-Json -Compress)
