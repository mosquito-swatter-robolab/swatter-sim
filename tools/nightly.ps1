[CmdletBinding(DefaultParameterSetName = 'Nightly')]
param(
    [Parameter(ParameterSetName = 'Nightly')]
    [string[]]$Targets = @('hit', 'stats', 'seeds', 'runner', 'stubs'),
    [Parameter(ParameterSetName = 'Nightly')]
    [switch]$SkipSlow,
    [Parameter(ParameterSetName = 'Nightly')]
    [switch]$SkipMutation,
    [Parameter(Mandatory, ParameterSetName = 'Worker', DontShow)]
    [string]$WorkerTarget,
    [Parameter(Mandatory, ParameterSetName = 'Worker', DontShow)]
    [string]$ReportDirectory,
    [Parameter(Mandatory, ParameterSetName = 'Worker', DontShow)]
    [string]$Commit
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repository = Split-Path -Parent $PSScriptRoot

function Get-MutationTargets($Names) {
    $seen = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($name in $Names) {
        if ([string]::IsNullOrWhiteSpace($name) -or
            $name.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
            -not (Test-Path -LiteralPath (Join-Path $repository "mutation/$name.toml") -PathType Leaf)) {
            throw "Unknown mutation target '$name'. Expected mutation/$name.toml."
        }
        if ($seen.Add($name)) { $name }
    }
}

function Get-NightlyCommit {
    $changes = @(git -C $repository status --porcelain --untracked-files=all -- src/ tests/)
    if ($LASTEXITCODE -ne 0) { throw "git status failed (exit $LASTEXITCODE)." }
    if ($changes.Count -gt 0) {
        throw "Commit changes under src/ or tests/ before running nightly.`n$($changes -join "`n")"
    }
    $head = git -C $repository rev-parse --verify HEAD
    if ($LASTEXITCODE -ne 0) { throw "Could not resolve HEAD (exit $LASTEXITCODE)." }
    $head
}

function Invoke-WorktreeGit($Arguments, $Log) {
    & git -C $repository @Arguments 2>&1 | Out-File -LiteralPath $Log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        throw "git $($Arguments[0..1] -join ' ') failed (exit $LASTEXITCODE). See $Log."
    }
}

function ConvertFrom-MutationRecord($Line) {
    $record = ConvertFrom-Json -InputObject $Line -AsHashtable -NoEnumerate
    if ($record -isnot [array] -or $record.Count -ne 2 -or
        $record[0] -isnot [System.Collections.IDictionary] -or
        ($null -ne $record[1] -and $record[1] -isnot [System.Collections.IDictionary])) {
        throw 'Expected a cosmic-ray dump record containing a job and result.'
    }
    @{ Job = $record[0]; Result = $record[1] }
}

function Test-MutationBaseline($CosmicRay, $Config, $Log) {
    $baseline = Join-Path (Get-Location).Path '.nightly-baseline.sqlite'
    if (Test-Path -LiteralPath $baseline) { throw "Baseline path already exists: $baseline." }
    & $CosmicRay baseline $Config --session-file $baseline 2>&1 |
        Out-File -LiteralPath $Log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "cosmic-ray baseline exited $LASTEXITCODE." }
    $lines = @(& $CosmicRay dump $baseline 2>> $Log)
    if ($LASTEXITCODE -ne 0) { throw "cosmic-ray baseline dump exited $LASTEXITCODE." }
    if ($lines.Count -ne 1) { throw 'Expected one result from the baseline session.' }
    $result = (ConvertFrom-MutationRecord $lines[0]).Result
    if ($null -eq $result -or $result['worker_outcome'] -ne 'normal' -or
        $result['test_outcome'] -ne 'survived') {
        if ($null -ne $result) { Add-Content -LiteralPath $Log -Value $lines[0] -Encoding utf8 }
        throw 'Baseline did not record a successful test run.'
    }
}

function Get-SurvivorLines($Job, $Diff) {
    foreach ($mutation in $Job['mutations']) {
        '{0} occurrence={1} line={2}' -f $mutation.operator_name, $mutation.occurrence, $mutation.start_pos[0]
    }
    $inHunk = $false
    foreach ($line in ($Diff -split '\r?\n')) {
        if ($line -eq '--- mutation diff ---') { $inHunk = $false }
        if ($line.StartsWith('@@ ')) { $inHunk = $true }
        if ($inHunk -and ($line.StartsWith('+') -or $line.StartsWith('-'))) { $line }
    }
    ''
}

function Read-MutationResults($CosmicRay, $Session, $Log, $Survivors, $Counts) {
    $lines = @(& $CosmicRay dump $Session 2>> $Log)
    if ($LASTEXITCODE -ne 0) { throw "cosmic-ray dump exited $LASTEXITCODE." }
    foreach ($line in $lines) {
        $record = ConvertFrom-MutationRecord $line
        $result = $record.Result
        if ($null -eq $result) {
            $Counts.pending++
            continue
        }
        $outcome = $result['test_outcome']
        if ($outcome -eq 'survived') {
            $Counts.survived++
            Get-SurvivorLines $record.Job $result['diff'] |
                Add-Content -LiteralPath $Survivors -Encoding utf8
        } elseif ($outcome -eq 'killed') {
            $Counts.killed++
        } elseif ($outcome -eq 'incompetent' -and
            $result['output'] -clike '*UnicodeDecodeError*' -and $result['output'] -clike '*TestOutcome.KILLED*') {
            $Counts.killed++
            $Counts.killed_undecoded++
        } else {
            $Counts.incompetent++
            Add-Content -LiteralPath $Log -Value $line -Encoding utf8
        }
    }
}

function Get-MutationTotal($Counts) {
    $Counts.killed + $Counts.survived + $Counts.incompetent + $Counts.pending
}

function Get-SuspectReasons($Counts, $Seconds) {
    if ($Counts.killed -eq 0) { 'zero killed mutants' }
    if ($Counts.incompetent -gt 0) { "$($Counts.incompetent) incompetent result(s)" }
    if ($Counts.pending -gt 0) { "$($Counts.pending) pending result(s)" }
    $total = Get-MutationTotal $Counts
    if ($total -gt 0 -and $Seconds -lt 0.5 * $total) {
        'exec averaged under 0.5 seconds per mutant ({0:F3} seconds for {1})' -f $Seconds, $total
    }
}

function Invoke-MutationSession($Target, $Report, $Log, $Counts) {
    $config = Join-Path 'mutation' "$Target.toml"
    $session = Join-Path $Report "$Target.sqlite"
    $survivors = Join-Path $Report "$Target-survivors.txt"
    $scripts = Join-Path $repository '.venv/Scripts'
    $cosmicRay = Join-Path $scripts 'cosmic-ray.exe'
    $env:PATH = "$scripts$([IO.Path]::PathSeparator)$env:PATH"
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'

    & $cosmicRay init $config $session 2>&1 | Out-File -LiteralPath $Log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "cosmic-ray init exited $LASTEXITCODE." }
    try {
        Test-MutationBaseline $cosmicRay $config $Log
    } catch {
        Add-Content -LiteralPath $Log -Value "Baseline failed: $($_.Exception.Message)" -Encoding utf8
        return 'baseline failed'
    }

    $timer = [Diagnostics.Stopwatch]::StartNew()
    & $cosmicRay exec $config $session 2>&1 | Out-File -LiteralPath $Log -Append -Encoding utf8
    $execExit = $LASTEXITCODE
    $timer.Stop()
    Read-MutationResults $cosmicRay $session $Log $survivors $Counts
    $reasons = @(Get-SuspectReasons $Counts $timer.Elapsed.TotalSeconds)
    if ($execExit -ne 0) { $reasons += "cosmic-ray exec exited $execExit" }
    if ($reasons.Count -gt 0) { return "suspect: $($reasons -join ', ')" }
    'ok'
}

function New-MutationCounts {
    @{ killed = 0; survived = 0; incompetent = 0; pending = 0; killed_undecoded = 0 }
}

function Format-MutationSummary($Target, $Counts, $Status) {
    $total = Get-MutationTotal $Counts
    $scored = $Counts.killed + $Counts.survived
    $score = 'n/a'
    if ($scored -gt 0) {
        $score = ($Counts.killed / $scored).ToString('F3', [Globalization.CultureInfo]::InvariantCulture)
    }
    "$Target total=$total killed=$($Counts.killed) survived=$($Counts.survived) " +
        "incompetent=$($Counts.incompetent) pending=$($Counts.pending) " +
        "killed_undecoded=$($Counts.killed_undecoded) raw_score=$score $Status"
}

function Invoke-MutationTarget($Target, $Report, $Head, $Counts) {
    $log = Join-Path $Report "$Target.log"
    $treeName = "$(Split-Path -Leaf $repository)-mutation-$Target"
    $tree = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $repository) $treeName))
    $created = $false
    try {
        Set-Content -LiteralPath $log -Value "Target $Target at $Head" -Encoding utf8
        Set-Content -LiteralPath (Join-Path $Report "$Target-survivors.txt") -Value '' -NoNewline -Encoding utf8
        foreach ($suffix in @('', '-journal', '-shm', '-wal')) {
            $sessionFile = Join-Path $Report "$Target.sqlite$suffix"
            if (Test-Path -LiteralPath $sessionFile) { Remove-Item -LiteralPath $sessionFile -Force }
        }
        if (Test-Path -LiteralPath $tree) {
            if ((Get-Item -LiteralPath $tree -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Worktree path is a reparse point: $tree."
            }
            Invoke-WorktreeGit @('worktree', 'remove', '--force', $tree) $log
        }
        Invoke-WorktreeGit @('worktree', 'add', '--detach', $tree, $Head) $log
        $created = $true
        Push-Location -LiteralPath $tree
        try { $status = Invoke-MutationSession $Target $Report $log $Counts }
        finally { Pop-Location }
    } catch {
        $status = "suspect: $($_.Exception.Message)"
        Add-Content -LiteralPath $log -Value $status -Encoding utf8
    } finally {
        if ($created) {
            try { Invoke-WorktreeGit @('worktree', 'remove', '--force', $tree) $log }
            catch {
                Add-Content -LiteralPath $log -Value $_.Exception.Message -Encoding utf8
                if ($status -eq 'ok') { $status = "suspect: $($_.Exception.Message)" }
            }
        }
    }
    $status
}

function Start-MutationProcess($Target, $Report, $Head) {
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = Join-Path $PSHOME 'pwsh.exe'
    $start.WorkingDirectory = $repository
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = [Text.Encoding]::UTF8
    $start.StandardErrorEncoding = [Text.Encoding]::UTF8
    foreach ($argument in @('-NoProfile', '-NonInteractive', '-File', $PSCommandPath,
            '-ReportDirectory', $Report, '-Commit', $Head, '-WorkerTarget', $Target)) {
        $start.ArgumentList.Add($argument)
    }
    $process = [Diagnostics.Process]::Start($start)
    @{
        Process = $process
        Output = $process.StandardOutput.ReadToEndAsync()
        Errors = $process.StandardError.ReadToEndAsync()
    }
}

function Complete-MutationProcess($Target, $Worker, $Report) {
    try {
        $Worker.Process.WaitForExit()
        $line = $Worker.Output.GetAwaiter().GetResult().Trim()
        $errors = $Worker.Errors.GetAwaiter().GetResult().Trim()
        $log = Join-Path $Report "$Target.log"
        if ($errors) { Add-Content -LiteralPath $log -Value $errors -Encoding utf8 }
        $exitCode = $Worker.Process.ExitCode
        if (-not $line -or $line -match '[\r\n]' -or $exitCode -notin @(0, 1)) {
            $reason = "worker did not report a result (exit $exitCode). See $log."
            $line = Format-MutationSummary $Target (New-MutationCounts) "suspect: $reason"
            $exitCode = 1
        }
        @{ Line = $line; Passed = $exitCode -eq 0 }
    } finally {
        $Worker.Process.Dispose()
    }
}

function Invoke-MutationTargets($Names, $Report, $Head) {
    $workers = [ordered]@{}
    foreach ($name in $Names) {
        try { $workers[$name] = Start-MutationProcess $name $Report $Head }
        catch { $workers[$name] = $_.Exception }
    }
    foreach ($name in $Names) {
        $worker = $workers[$name]
        if ($worker -is [Exception]) {
            $message = "could not start worker: $($worker.Message)"
            Set-Content -LiteralPath (Join-Path $Report "$name.log") -Value $message -Encoding utf8
            @{ Line = (Format-MutationSummary $name (New-MutationCounts) "suspect: $message"); Passed = $false }
        } else {
            Complete-MutationProcess $name $worker $Report
        }
    }
}

function Invoke-SlowSuites($Report) {
    $log = Join-Path $Report 'slow.log'
    $python = Join-Path $repository '.venv/Scripts/python.exe'
    Push-Location -LiteralPath $repository
    try {
        & $python -m pytest -m 'slow or mc' -q 2>&1 | Out-File -LiteralPath $log -Encoding utf8
        $exitCode = $LASTEXITCODE
        $lastLine = Get-Content -LiteralPath $log | Where-Object { $_.Trim() } | Select-Object -Last 1
        if ($exitCode -eq 0 -and $lastLine) { return @{ Line = "slow $lastLine"; Passed = $true } }
        @{ Line = "slow failed (exit $exitCode) $lastLine"; Passed = $false }
    } catch {
        Add-Content -LiteralPath $log -Value $_.Exception.Message -Encoding utf8
        @{ Line = "slow failed: $($_.Exception.Message)"; Passed = $false }
    } finally {
        Pop-Location
    }
}

function Invoke-Nightly($Names, $Head, $Date) {
    $report = Join-Path $repository "reports/nightly-$Date"
    New-Item -ItemType Directory -Path $report -Force | Out-Null
    $summary = Join-Path $report 'summary.txt'
    Set-Content -LiteralPath $summary -Value "$Date $Head RUNNING" -Encoding utf8
    $results = @()
    if (-not $SkipMutation) { $results += @(Invoke-MutationTargets $Names $report $Head) }
    $slow = @{ Line = 'slow skipped'; Passed = $true }
    if (-not $SkipSlow) { $slow = Invoke-SlowSuites $report }
    $results += $slow
    $failed = @($results | Where-Object { -not $_.Passed }).Count -gt 0
    $verdict = if ($failed) { 'FAIL' } else { 'PASS' }
    $lines = @("$Date $Head $verdict") + @($results | ForEach-Object { $_.Line })
    Set-Content -LiteralPath $summary -Value $lines -Encoding utf8
    $lines | Write-Host
    [int]$failed
}

try {
    if ($PSCmdlet.ParameterSetName -eq 'Worker') {
        $target = Get-MutationTargets @($WorkerTarget)
        [Console]::OutputEncoding = [Text.Encoding]::UTF8
        $counts = New-MutationCounts
        $status = Invoke-MutationTarget $target $ReportDirectory $Commit $counts
        Format-MutationSummary $target $counts $status
        exit ([int]($status -ne 'ok'))
    }
    $names = @(Get-MutationTargets $Targets)
    $head = Get-NightlyCommit
    if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'Nightly requires PowerShell 7 (pwsh).' }
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try { $key = [BitConverter]::ToString($sha256.ComputeHash(
                [Text.Encoding]::UTF8.GetBytes($repository.ToUpperInvariant()))) }
    finally { $sha256.Dispose() }
    $mutex = [Threading.Mutex]::new($false, "nightly-$key")
    $locked = $false
    try {
        try { $locked = $mutex.WaitOne(0) }
        catch [Threading.AbandonedMutexException] { $locked = $true }
        if (-not $locked) { throw 'A nightly run is already active for this repository.' }
        $code = Invoke-Nightly $names $head (Get-Date -Format 'yyyyMMdd')
    } finally {
        if ($locked) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
    exit $code
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
