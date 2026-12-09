# 断点续传拉取 unsloth/Qwen4-35B-A3B-GGUF（默认 UD-IQ4_XS：20.52GB 主体 + 11.52GB engram）
# 支持 -Source modelscope (默认，实测单流 3.34 MB/s) 或 -Source hf (走 127.0.0.1:7890)
param(
  [ValidateSet('UD-IQ4_XS','UD-Q3_K_XL','UD-Q4_K_M','UD-Q4_K_XL')]
  [string]$Quant = 'UD-IQ4_XS',
  [ValidateSet('modelscope','hf')]
  [string]$Source = 'modelscope',
  [switch]$WithMtp
)
$ErrorActionPreference = 'Stop'
$dir = 'C:\models\qwen4-35b-a3b'
New-Item -ItemType Directory -Path $dir -Force | Out-Null

$baseUrl = if ($Source -eq 'modelscope') {
  'https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master'
} else {
  'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main'
}

$files = @(
  "$Quant/Qwen4-35B-A3B-$Quant-00001-of-00002.gguf",
  "$Quant/Qwen4-35B-A3B-$Quant-00002-of-00002.gguf"
)
if ($WithMtp) {
  $files += 'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
}

foreach ($rel in $files) {
  $name = Split-Path -Leaf $rel
  $out = Join-Path $dir $name
  $url = "$baseUrl/$rel"
  Write-Host "[pull] $name <- $Source"
  $curlArgs = @('-L', '-C', '-', '--retry', '5', '--retry-delay', '5', '-o', $out, $url)
  if ($Source -eq 'hf') { $curlArgs = @('-x', 'http://127.0.0.1:7890') + $curlArgs }
  & curl.exe @curlArgs
  if ($LASTEXITCODE -ne 0) { throw "下载失败 ($LASTEXITCODE): $name" }
}
Write-Host "[pull] 全部完成 -> $dir"
