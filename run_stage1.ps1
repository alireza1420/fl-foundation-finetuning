$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP="$PSScriptRoot\.tmp"; $env:TMP=$env:TEMP
$env:HF_HOME="$PSScriptRoot\.cache\hf"; $env:TORCH_HOME="$PSScriptRoot\.cache\torch"
$env:PYTHONDONTWRITEBYTECODE='1'
# Keep the laptop awake only while this process runs; no system setting is changed.
Add-Type -Name Power -Namespace Native -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[Native.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
try {
    $timeLimit=(Get-Date).AddHours(2)
    while (!(Test-Path data\verified_files.json) -or !(Test-Path runs\cuda-ready.txt)) {
        if ((Get-Date) -gt $timeLimit) { throw 'Timed out waiting for verified data and CUDA readiness.' }
        Start-Sleep -Seconds 10
    }
    $python='.\.venv\Scripts\python.exe'
    foreach ($r in @(@{name='tiny_pilot'; model='tiny'; limit='3'},@{name='tiny_validation';model='tiny'},@{name='tiny_repeat';model='tiny'},@{name='small_validation';model='small'})) {
        $argv=@('-u','-B','baseline.py','--run',$r.name,'--model',$r.model)
        if ($r.limit) { $argv+=@('--limit',$r.limit) }
        & $python @argv
        if ($LASTEXITCODE -ne 0) { throw "$($r.name) stopped ($LASTEXITCODE)" }
        if ($r.name -eq 'tiny_repeat') {
            $first=Import-Csv runs\tiny_validation\per_image.csv
            $repeat=Import-Csv runs\tiny_repeat\per_image.csv
            if (Compare-Object $first $repeat -Property filename,mask_sha256,dice,iou) { throw 'Validation re-run did not reproduce mask hashes and metrics.' }
            'Identical mask hashes and metrics on the repeated validation split.' | Set-Content runs\determinism.txt
        }
    }
    'Stage 1 and same-family validation comparison complete. Test split not scored.' | Set-Content runs\stage1-complete.txt
} finally {
    [Native.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
}
