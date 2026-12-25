param([switch]$SkipInstall, [switch]$SkipPrepare, [switch]$SkipTest, [switch]$RefreshAssets)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        py -3.14 -m venv .venv
        if ($LASTEXITCODE) { throw 'Install 64-bit CPython 3.14 with Tk.' }
    }
    function Invoke-DesktopPython {
        & $python @args
        if ($LASTEXITCODE) { throw "Python failed ($LASTEXITCODE)" }
    }
    if (!$SkipInstall) {
        Invoke-DesktopPython -m pip install -r desktop/requirements.txt
    }
    if ($RefreshAssets -and !$SkipPrepare) {
        Invoke-DesktopPython -m desktop.prepare
    }
    $opts = @('-m','PyInstaller','--noconfirm','--onefile','--windowed','--noupx','--distpath','dist/Compare',
        '--name','MSR-EDDA','--icon',"$PSScriptRoot\desktop\assets\app.ico",'--specpath','build','--paths',$PSScriptRoot,
        '--add-data',"$PSScriptRoot\desktop\assets\app.ico:desktop/assets")
    foreach ($asset in @('best.pt','jnu.npz','spectral.npz','experiment.json')) {
        $opts += @('--add-data',"$PSScriptRoot\desktop\assets\${asset}:desktop/assets")
    }
    foreach ($module in @('IPython','pytest','tensorboard','torchvision','torchaudio','notebook','scipy','pandas','cv2')) {
        $opts += @('--exclude-module',$module)
    }
    Invoke-DesktopPython @opts desktop/main.py
    if (!$SkipTest) {
        $qa = "qa\exe-$(Get-Date -Format yyyyMMdd-HHmmss)"
        $proc = Start-Process -FilePath '.\dist\Compare\MSR-EDDA.exe' -ArgumentList "--self-test $qa" -PassThru -Wait
        if ($proc.ExitCode -or !(Test-Path -LiteralPath "$qa\passed.json")) {
            throw 'EXE self-test failed. Check %TEMP%\MSR-EDDA-error.log'
        }
        Write-Host "QA: $qa"
    }
    Get-FileHash -LiteralPath '.\dist\Compare\MSR-EDDA.exe'
} finally {
    Pop-Location
}
