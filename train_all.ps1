# Cały cykl treningowy od zera (potok ze skrótami):
#   1) demonstracje nauczyciela (jazda ogólna + decyzje skrót/droga, wybierane po wyniku),
#   2) uczenie przez naśladowanie (BC),
#   3) kierowca "średni" dostrajany PPO (ściga się z kopiami samego siebie - self-play),
#   4) charaktery clean / racer / risky z modelu "średniego",
#   5) turniej i test decyzji o skrócie.
# Uruchom w środowisku treningowym:
#   .\.venv-train\Scripts\Activate.ps1
#   .\train_all.ps1 -Envs 4
param([int]$Envs = 4, [int]$Steps = 1500000)
$ErrorActionPreference = "Stop"
$Steps2 = $Steps * 2
$env:OMP_NUM_THREADS = "1"

function Run($cmd) {
    Write-Host ">>> $cmd" -ForegroundColor Cyan
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "Polecenie zakonczylo sie bledem: $cmd" }
}

if (Test-Path models\average.npz) {
    $old = "models_stare_" + (Get-Date -Format "yyyyMMdd_HHmm")
    Write-Host "Stare modele przenosze do $old" -ForegroundColor Yellow
    Move-Item models $old
    New-Item -ItemType Directory models | Out-Null
}
New-Item -ItemType Directory -Force models | Out-Null
New-Item -ItemType Directory -Force data | Out-Null

# 1-2) demonstracje i naśladowanie
Run "python tools\make_demos.py --branch 700 --general 200 --tracks 16 --out data\demos.npz --procs $Envs"
Run "python tools\bc_train.py --demos data\demos.npz --out models\bc --epochs 150 --lr 2e-3"
Run "python tools\shortcut_test.py --model models\bc.npz --n 60"

# 3) kierowca "średni" z modelu BC (krytyk rozgrzewany 100 tys. kroków; demonstracje pilnują skrótów; self-play)
Run "python train_ppo.py --character average --init models\bc.zip --opp-models models\bc.npz --bc-demos data\demos.npz --shortcut-start-prob 0.6 --self-play 250000 --freeze-actor 100000 --timesteps $Steps --envs $Envs --out models\average"

# 4) charaktery: każdy zaczyna od modelu "średniego" i ściga się z nim oraz z własnymi kopiami
Run "python train_ppo.py --character clean --init models\average.zip --opp-models models\average.npz --shortcut-start-prob 0.5 --self-play 250000 --freeze-actor 100000 --timesteps $Steps --envs $Envs --out models\clean"
Run "python train_ppo.py --character risky --init models\average.zip --opp-models models\average.npz --bc-demos data\demos.npz --shortcut-start-prob 0.6 --self-play 250000 --freeze-actor 100000 --timesteps $Steps --envs $Envs --out models\risky"
# racer trenowany na końcu, przeciw silnemu risky, 2x dłużej
Run "python train_ppo.py --character racer --init models\average.zip --opp-models models\risky.npz --bc-demos data\demos.npz --shortcut-start-prob 0.6 --self-play 250000 --freeze-actor 100000 --timesteps $Steps2 --envs $Envs --out models\racer"

# 5) ocena
Run "python tools\tournament.py --models average=models\average.npz clean=models\clean.npz racer=models\racer.npz risky=models\risky.npz --tracks 8 --rotations 3 --laps 2"
foreach ($c in "average", "clean", "racer", "risky") {
    Write-Host "=== test decyzji o skrocie: $c ===" -ForegroundColor Cyan
    Run "python tools\shortcut_test.py --model models\$c.npz --n 60"
}
