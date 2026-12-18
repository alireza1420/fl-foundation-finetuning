$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP="$PSScriptRoot\.tmp"; $env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
if (!(Test-Path 'runs\lora_pilot\complete.txt')) { throw 'Verify the three-update GPU pilot first.' }
Start-Transcript -LiteralPath 'runs\lora-overnight.log' | Out-Null
Add-Type -Name Power -Namespace Native -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[Native.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
try {
    foreach ($name in 'lora_validation','lora_repeat') {
        & '.\.venv\Scripts\python.exe' -u -B train_lora.py --run $name --epochs 3
        if ($LASTEXITCODE -ne 0) { throw "$name failed ($LASTEXITCODE); do not advance to FL." }
    }
    $a=Import-Csv runs\lora_validation\best_validation.csv
    $b=Import-Csv runs\lora_repeat\best_validation.csv
    $ra=Get-Content 'runs\lora_validation\best_summary.json' -Raw | ConvertFrom-Json
    $rb=Get-Content 'runs\lora_repeat\best_summary.json' -Raw | ConvertFrom-Json
    if ($ra.epoch -ne $rb.epoch -or (Compare-Object $a $b -Property filename,mask_sha256,dice,iou)) {
        throw 'Fine-tuning repeat produced different best-epoch masks; inspect before FL.'
    }
    'Repeat selected the same epoch with identical validation masks and scores.' | Set-Content runs\lora-determinism.txt
    if(Test-Path 'report_stage2.py') {
        & '.\.venv\Scripts\python.exe' -B report_stage2.py
        if($LASTEXITCODE -ne 0) { throw 'Training complete, but report generation failed.' }
    }
    'Stage 2 adaptation comparison complete; held-out test is still locked. Review before FL.' | Set-Content runs\stage2-complete.txt
} finally {
    [Native.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    Stop-Transcript | Out-Null
}
