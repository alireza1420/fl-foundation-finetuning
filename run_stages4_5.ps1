$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP="$PSScriptRoot\.tmp"; $env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
if (!(Test-Path 'runs\fed_lora_pilot_matched\complete.txt')) { throw 'Verify the matched adapter GPU pilot first.' }
Start-Transcript -LiteralPath 'runs\fed-lora-overnight.log' | Out-Null
Add-Type -Name Power -Namespace Native -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[Native.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
try {
    & '.\.venv\Scripts\python.exe' -u -B fed_lora.py --run fed_lora_validation --rank 16 --rounds 3
    if($LASTEXITCODE -ne 0) { throw 'Stage 4 GPU run failed; do not start Stage 5.' }
    & '.\.venv\Scripts\python.exe' -B report_fed_lora.py
    if($LASTEXITCODE -ne 0) { throw 'Stage 4 report failed; do not start Stage 5.' }
    'Stage 4 verified and reported; test set untouched.' | Set-Content runs\stage4-complete.txt
    & '.\.venv\Scripts\python.exe' -u -B fed_lora.py --run fed_lora_rank8 --rank 8 --rounds 3
    if($LASTEXITCODE -ne 0) { throw 'Stage 5 GPU run failed.' }
    & '.\.venv\Scripts\python.exe' -B report_fed_lora.py --rank8
    if($LASTEXITCODE -ne 0) { throw 'Stage 5 report failed.' }
    'Stage 5 pre-specified rank comparison verified and reported; test set untouched.' | Set-Content runs\stage5-complete.txt
} finally {
    [Native.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    Stop-Transcript | Out-Null
}
