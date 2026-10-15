#!/usr/bin/env bash
# CIFAR-100 single-seed journal pilot (23 sequential runs, seed=0).
# All runs pin local_learning_rate=0.01 to prevent NaN divergence at task 3.
# Preview: DRY_RUN=1 bash scripts/run_pilot_cifar100.sh
# Run:     bash scripts/run_pilot_cifar100.sh
# Re-run existing outputs: FORCE=1 bash scripts/run_pilot_cifar100.sh

set -uo pipefail

BASE_CONFIG="hparams/cifar100/Ours_v2_cifar100.json"
LOG_DIR="logs/pilot"
SUMMARY="$LOG_DIR/summary.tsv"
TOTAL=23
index=0

mkdir -p "$LOG_DIR"
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    printf 'note\texit_code\twall_seconds\n' > "$SUMMARY"
fi

output_exists() {
    local note=$1
    [[ -d out ]] && find out -mindepth 1 -maxdepth 1 -type d -name "*_${note}" -print -quit | grep -q .
}

gpu_snapshot() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        printf 'GPU: '
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || printf 'unavailable\n'
    else
        printf 'GPU: nvidia-smi unavailable\n'
    fi
}

run_one() {
    local note=$1
    local command=$2
    local start_epoch end_epoch wall exit_code

    index=$((index + 1))
    printf '\n[%d/%d] %s\n' "$index" "$TOTAL" "$note"

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '%s\n' "$command"
        return
    fi

    if [[ "${FORCE:-0}" != "1" ]] && output_exists "$note"; then
        printf 'SKIPPED (exists)\n'
        printf '%s\t%s\t%s\n' "$note" 'SKIPPED (exists)' 0 >> "$SUMMARY"
        return
    fi

    gpu_snapshot
    printf 'Start: %s\n' "$(date --iso-8601=seconds)"
    start_epoch=$(date +%s)
    eval "$command" >"$LOG_DIR/$note.log" 2>&1
    exit_code=$?
    end_epoch=$(date +%s)
    wall=$((end_epoch - start_epoch))
    printf 'End: %s (exit=%d, wall=%ss)\n' "$(date --iso-8601=seconds)" "$exit_code" "$wall"
    printf '%s\t%d\t%d\n' "$note" "$exit_code" "$wall" >> "$SUMMARY"
}

run_json() {
    local note=$1
    local expression=$2
    run_one "$note" "jq '$expression | .local_learning_rate=0.01' $BASE_CONFIG | conda run --no-capture-output -n FCL python system/main.py --cfp /dev/stdin --offlog True --log True --note $note"
}

run_json baseline_seed0 '.seed=0'

run_one fedrua_paper_seed0 "sed 's/^seed:.*/seed: 0/; s/^note:.*/note: fedrua_paper_seed0/; s/^local_learning_rate:.*/local_learning_rate: 0.01/' configs/fedrua_paper.yaml > /tmp/fedrua_seed0.yaml && conda run --no-capture-output -n FCL python system/main.py --cfp /tmp/fedrua_seed0.yaml --offlog True --log True --note fedrua_paper_seed0"

for mode in synchronous fixed_groups uniform_speed poisson_clock; do
    if [[ "$mode" == synchronous ]]; then async_mode=false; else async_mode=true; fi
    run_json "async_${mode}_seed0" ".seed=0 | .async_mode=$async_mode | .client_task_speed_distribution=\"$mode\" | .num_speed_groups=2 | .max_task_lag=2"
done

for rm in none entropy mutual_information bn_realism trust_only multi_signal calibrated; do
    run_json "rel_${rm}_seed0" ".seed=0 | .reliability_mode=\"$rm\" | .generator_distillation=true | .adv=0.0"
done

for bm in none fgsm pgd_light margin_regularization prototype_margin; do
    run_json "boundary_${bm}_seed0" ".seed=0 | .boundary_mode=\"$bm\" | .reliability_mode=\"multi_signal\" | .generator_distillation=true | .adv=0.0"
done

for cf in 0.0 0.2 0.4; do
    run_json "robust_cf${cf}_seed0" ".seed=0 | .robustness_mode=\"corrupted_uploads\" | .corrupted_client_fraction=$cf | .label_noise_rate=0.2 | .malicious_confidence_attack=true | .reliability_mode=\"multi_signal\" | .use_filter=true"
done

for agg in synthetic_distillation logit_distillation; do
    run_json "hetero_${agg}_seed0" ".seed=0 | .model_heterogeneity=true | .client_model_pool=[\"small_cnn\",\"resnet18\",\"mobilenetv2\",\"lightweight_resnet\"] | .server_model=\"resnet18\" | .aggregation_mode=\"$agg\""
done

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    printf '\nPilot summary:\n'
    column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
    ok=$(awk -F '\t' 'NR > 1 && $2 == 0 { count++ } END { print count+0 }' "$SUMMARY")
    failed=$(awk -F '\t' 'NR > 1 && $2 != 0 && $2 != "SKIPPED (exists)" { count++ } END { print count+0 }' "$SUMMARY")
    printf 'PILOT COMPLETE: %d ok, %d failed\n' "$ok" "$failed"
fi
