$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP="$PSScriptRoot\.tmp"; $env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
if (!(Test-Path 'runs\fedavg_pilot_deterministic\complete.txt')) { throw 'Verify the GPU FedAvg pilot before the full run.' }
Start-Transcript -LiteralPath 'runs\fedavg-overnight.log' | Out-Null
Add-Type -Name Power -Namespace Native -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[Native.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
try {
    & '.\.venv\Scripts\python.exe' -u -B fedavg.py --run fedavg_validation --rounds 3
    if($LASTEXITCODE -ne 0) { throw "Stage 3 GPU run failed ($LASTEXITCODE)" }
    if(Test-Path 'report_fedavg.py') {
        & '.\.venv\Scripts\python.exe' -B report_fedavg.py
        if($LASTEXITCODE -ne 0) { throw 'Training complete, but report generation failed.' }
    }
    'Stage 3 plain FedAvg completed. Held-out test still untouched.' | Set-Content runs\stage3-complete.txt
} finally {
    [Native.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    Stop-Transcript | Out-Null
}
