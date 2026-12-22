param()
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$worker = "import sys; sys.path.insert(0,'experiments'); import landed_fruit_feeding_13 as r; r.OUT=r.ROOT/'reports'/'landed-fruit-feeding-14'/sys.argv.pop(1); r.main()"
foreach ($pose in 101,104) {
    foreach ($brain in 101,104) {
        if ($pose -eq 104 -and $brain -eq 104) { continue }
        foreach ($arm in 'labrum_zero','labrum_plus015') {
            $job = "p${pose}_b${brain}_${arm}"
            $dest = "reports/landed-fruit-feeding-14/$job"
            $source = if ($pose -eq 101) { 'reports/landed-fruit-feeding-08/seed101' } else { 'reports/landed-fruit-feeding-13/pose104' }
            if (Test-Path "$dest/pose$pose/brain${brain}_env000/$arm/run_proof.json") { continue }
            New-Item "$dest/pose$pose" -ItemType Directory -Force | Out-Null
            Copy-Item "$source/settled_state.*" "$dest/pose$pose/"
            & ./.flybody-policy-env/Scripts/python.exe -c $worker $job --pose-seed $pose --brain-seed $brain --environment-seed 0 --condition $arm 1> "$dest/run.log"
            if ($LASTEXITCODE -ne 0) { throw "$job failed" }
        }
    }
}
