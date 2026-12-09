# 重启云端网关（8799 多上游路由器，经 7890 代理）
#   cloud/* -> https://opencode.ai/inference/go/v1        (chat/completions)
#   comd/*  -> https://api.commandcode.ai/provider/v1     (responses)
# 与小千问网关（8788/restart-gateway.ps1）完全独立：进程、端口、账本都不共享。
#
# 用 WMI 创建进程，脱离调用者（DSH 工具进程）的进程树，
# 否则 DSH 重启时会把网关一起带走（2026-12-09 实测复现）。
# WMI 不继承环境变量，因此配置统一放 cloud-gw.env，由 python 自己读。
# 日志：C:\models\gemma4-e2b\cloud-gw.out（python 内部写，不靠 stdout 重定向）
# 回滚：Stop-Process 该进程即可；DSH 侧把模型切回 opencode-go / command 直连。

param(
    [string]$EnvFile = "C:\models\gemma4-e2b\cloud-gw.env",
    [int]$Port = 8799
)

$root = "C:\models\gemma4-e2b"
$py   = "C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe"
$srv  = Join-Path $root "dsh-gateway-cloud.py"
$log  = Join-Path $root "cloud-gw.out"

if (-not (Test-Path -LiteralPath $EnvFile)) {
    "WARN: 配置文件不存在，将使用代码默认值: $EnvFile"
}

Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*dsh-gateway-cloud*" } |
    ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Host "stopped $($_.ProcessId)"
    }

Start-Sleep -Milliseconds 400

# WMI 创建：父进程是 WmiPrvSE，不受 DSH 进程树清理影响
$cmd = "`"$py`" `"$srv`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = $cmd
    CurrentDirectory = $root
}
if ($r.ReturnValue -ne 0) {
    "WMI create failed: ReturnValue=$($r.ReturnValue)"
    exit 1
}
"launched pid=$($r.ProcessId)"

Start-Sleep -Seconds 2
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
    "gateway: port=$($h.port) proxy=$($h.proxy) debug=$($h.debug_prefix)"
    foreach ($k in $h.routes.Keys) {
        "  $k -> $($h.routes.$k)  key=$($h.key_loaded.$k)"
    }
} catch {
    "health FAILED: $($_.Exception.Message)"
    if (Test-Path $log) { Get-Content $log -Tail 10 }
}
