#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUFEL_OF1_PROVIDER="${CUFEL_OF1_PROVIDER:-$PWD/qlib}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_PRELOAD="${LD_PRELOAD:-/opt/conda/lib/libstdc++.so.6}"
python="${CUFEL_OF1_PYTHON:-$HOME/quant_shared/diffsformer_env/bin/python}"
original="$HOME/FactorVAE_session_factor_20261126"
session=upstream/session
market=upstream/market
test -f "$CUFEL_OF1_PROVIDER/course_overlay.json"
mkdir -p "$session/regime_factor/init" "$session/opponent_factor" results logs
ln -sfn "$original/regime_factor/init/late" "$session/regime_factor/init/late"
ln -sfn "$original/opponent_factor/init" "$session/opponent_factor/init"

run() {
    local name=$1
    shift
    [[ -f "logs/$name.ok" ]] && return 0
    date -Is
    echo "$name"
    "$python" -u "$@" > "logs/$name.log" 2>&1
    touch "logs/$name.ok"
}

run alpha "$market/forward_panel.py" panel
run price "$market/forward_panel.py" price
run observations "$session/data.py" confirm
run regime "$session/regime_factor/tape.py" &
regime=$!
run entry "$session/entry_factor/tape_entry.py" &
entry=$!
run risk "$session/opponent_factor/filter.py" &
risk=$!
run mapping "$session/entry_factor/entry_data.py" align confirm
for seed in 42 43 44 45 46; do
    run "teacher_$seed" "$market/forward_panel.py" cache --seed "$seed"
    run "adapter_$seed" "$session/joint_factor/stockdata.py" cache confirm "$seed"
done
wait "$regime"
wait "$entry"
wait "$risk"
run design "$session/regime_factor/panel.py" prep confirm
for seed in 42 43 44 45 46; do
    run "score_$seed" infer.py "$seed"
done
cp "$CUFEL_OF1_PROVIDER/course_overlay.json" results/
cp "$HOME/FactorVAE_rank_period_2025/base/panel/manifest.json" results/alpha158.json
cp "$market/confirm/panel/ready.json" results/features.json
cp "$session/panels/confirm/ready.json" results/design.json
cp "$session/regime_factor/panels/confirm/ready.json" results/regime.json
cp "$session/entry_factor/panels/confirm/ready.json" results/entry.json
cp "$session/opponent_factor/panels/confirm/ready.json" results/risk.json
touch results/inference_complete
