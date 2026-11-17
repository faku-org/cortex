# Corre train.py y lo retoma con --resume si muere (p. ej. reset del driver NVIDIA, evento nvlddmkm 153).
# Uso (desde la raíz del repo, desacoplado):
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-File','train\supervise.ps1','-RunId','base-125m-v1','-Config','configs\base-125m-full.json'
param(
  [Parameter(Mandatory)] [string] $RunId,
  [string] $Config = 'configs\base-125m.json',
  [int] $MaxRestarts = 10
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'train\.venv\Scripts\python.exe'
$runDir = Join-Path $root "runs\$RunId"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$sup = Join-Path $runDir 'supervise.log'
$ckpt = Join-Path $runDir 'ckpt\last.pt'

for ($i = 0; $i -le $MaxRestarts; $i++) {
  $targs = @('train.py', '--run-id', $RunId)
  if (Test-Path $ckpt) { $targs += '--resume' } else { $targs += @('--config', $Config) }
  Add-Content $sup "$(Get-Date -Format o) start attempt=$i args=$($targs -join ' ')"
  $p = Start-Process -FilePath $py -ArgumentList $targs -WorkingDirectory (Join-Path $root 'train') `
    -WindowStyle Hidden -PassThru -Wait `
    -RedirectStandardOutput (Join-Path $runDir "train.$i.log") `
    -RedirectStandardError (Join-Path $runDir "train.$i.err.log")
  Add-Content $sup "$(Get-Date -Format o) exit attempt=$i code=$($p.ExitCode)"
  if ($p.ExitCode -eq 0) { exit 0 }
  Start-Sleep -Seconds 30
}
Add-Content $sup "$(Get-Date -Format o) giving up after $MaxRestarts restarts"
exit 1
