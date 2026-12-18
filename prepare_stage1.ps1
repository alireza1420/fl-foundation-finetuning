$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP="$PSScriptRoot\.tmp"; $env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
Start-Transcript -LiteralPath 'runs\overnight.log' | Out-Null
Add-Type -Name Power -Namespace Native -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[Native.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
try {
    $timeLimit=(Get-Date).AddHours(2)
    do {
        if ((Get-Date) -gt $timeLimit) { throw 'Timed out before both SAM 2.1 checkpoint downloads completed.' }
        Start-Sleep -Seconds 10
        $ready = $false
        if ((Test-Path runs\environment.txt) -and (Test-Path checkpoints\sam2.1_hiera_small.pt)) {
            & 'C:\Python312\python.exe' -B -c "import zipfile; assert all(zipfile.is_zipfile('checkpoints/sam2.1_hiera_'+v+'.pt') for v in ('tiny','small'))" 2>$null
            $ready = $LASTEXITCODE -eq 0
        }
    } until ($ready)
    & '.\.venv\Scripts\python.exe' -B -c "import torch; from sam2.build_sam import build_sam2; assert torch.cuda.is_available(), 'CUDA required'; print(torch.__version__, torch.cuda.get_device_name(0))" | Tee-Object -FilePath runs\cuda-ready.txt
    if ($LASTEXITCODE -ne 0) { throw 'GPU/SAM 2 check failed; no segmentation run.' }
    & .\run_stage1.ps1
} finally {
    [Native.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    Stop-Transcript | Out-Null
}
