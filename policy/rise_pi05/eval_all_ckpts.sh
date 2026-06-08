#!/bin/bash
# Batch-evaluate multiple training steps of the same train_config_name.
# Calls eval_all_tasks.sh once per step, serially (each call uses all GPUs).
#
# Usage:
#   bash eval_all_ckpts.sh <train_config_name> <parent_ckpt_dir> <steps_csv> <gpus> [task_config] [seed] [dex_log] [batch_dir]
#
# Args:
#   train_config_name  openpi_value training config registered in config.py
#   parent_ckpt_dir    Parent dir whose immediate children are <step>/.
#                      e.g. .../checkpoints/<train_config>/<train_config>/
#   steps_csv          Comma-separated step ids, e.g. "10000,20000,30000".
#   gpus               Integer N (use GPUs 0..N-1) or comma-separated id list.
#   task_config        RoboTwin task config name (default: demo_clean).
#   seed               Eval seed (default: 0).
#   dex_log            1/0/true/false (default: 1; pass "" for default).
#   batch_dir          Outer batch dir; per-step results go under
#                      <batch_dir>/<train_config>__step<N>/
#                      (default: <repo>/eval_result/_rise_pi05_batch/<timestamp>)
#
# Example:
#   bash eval_all_ckpts.sh Policy_lerobot_robotwin_clean_all \
#       /.../checkpoints/Policy_lerobot_robotwin_clean_all/Policy_lerobot_robotwin_clean_all \
#       10000,20000,30000 8

set -u

train_config_name=${1:?Usage: $0 train_config_name parent_ckpt_dir steps_csv gpus [task_config] [seed] [dex_log] [batch_dir]}
parent_ckpt_dir=${2:?}
steps_csv=${3:?}
gpus_arg=${4:?}
task_config=${5:-demo_clean}
seed=${6:-0}
dex_log=${7:-1}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROBOTWIN_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

timestamp=$(date +%Y%m%d_%H%M%S)
batch_dir=${8:-"${ROBOTWIN_ROOT}/eval_result/_rise_pi05_batch/${timestamp}"}
mkdir -p "${batch_dir}"

# ----- parse steps ----------------------------------------------------------
IFS=',' read -ra steps <<<"${steps_csv}"
if [[ ${#steps[@]} -eq 0 ]]; then
    echo "ERROR: empty steps_csv" >&2
    exit 1
fi

# ----- pre-flight: every ckpt must exist before we start --------------------
# missing=()
# for step in "${steps[@]}"; do
#     ckpt_dir="${parent_ckpt_dir%/}/${step}"
#     if [[ ! -d "${ckpt_dir}" ]]; then
#         missing+=("${ckpt_dir}")
#     fi
# done
# if [[ ${#missing[@]} -gt 0 ]]; then
#     echo "ERROR: the following checkpoint dirs do not exist:" >&2
#     for m in "${missing[@]}"; do echo "  ${m}" >&2; done
#     exit 1
# fi

batch_summary="${batch_dir}/BATCH_SUMMARY.txt"
: >"${batch_summary}"

echo "============================================================"
echo "  rise_pi05 multi-ckpt batch eval"
echo "  train_config_name : ${train_config_name}"
echo "  parent_ckpt_dir   : ${parent_ckpt_dir}"
echo "  steps             : ${steps[*]}"
echo "  gpus              : ${gpus_arg}"
echo "  task_config       : ${task_config}"
echo "  seed              : ${seed}"
echo "  dex_log           : ${dex_log}"
echo "  batch_dir         : ${batch_dir}"
echo "============================================================"

{
    echo "train_config_name=${train_config_name}"
    echo "parent_ckpt_dir=${parent_ckpt_dir}"
    echo "steps=${steps[*]}"
    echo "gpus=${gpus_arg}"
    echo "task_config=${task_config}"
    echo "seed=${seed}"
    echo "dex_log=${dex_log}"
    echo "started_at=$(date -Iseconds)"
} >"${batch_dir}/batch.meta"

# Forward Ctrl-C: kill the current child eval_all_tasks.sh and exit.
current_child=""
trap '
    echo "Interrupted, killing child workers...";
    [[ -n "${current_child}" ]] && kill -- -"${current_child}" 2>/dev/null;
    exit 130
' INT TERM

# ----- run each step --------------------------------------------------------
n_total=${#steps[@]}
i=0
overall_rc=0
for step in "${steps[@]}"; do
    i=$((i + 1))
    ckpt_dir="${parent_ckpt_dir%/}/${step}"
    step_log_dir="${batch_dir}/${train_config_name}__step${step}"

    echo
    echo "------------------------------------------------------------"
    echo " [${i}/${n_total}] step=${step}"
    echo "   ckpt_dir    : ${ckpt_dir}"
    echo "   step_log_dir: ${step_log_dir}"
    echo "------------------------------------------------------------"

    # Use a process group so Ctrl-C cleanup can reach grandchildren.
    setsid bash "${SCRIPT_DIR}/eval_all_tasks.sh" \
        "${train_config_name}" \
        "${ckpt_dir}" \
        "${dex_log}" \
        "${gpus_arg}" \
        "${task_config}" \
        "${seed}" \
        "${step_log_dir}" &
    current_child=$!
    wait "${current_child}"
    rc=$?
    current_child=""

    if [[ ${rc} -eq 0 ]]; then
        echo "OK   step=${step}" >>"${batch_summary}"
    else
        echo "FAIL step=${step} rc=${rc}" >>"${batch_summary}"
        overall_rc=$((overall_rc + 1))
    fi

    # Pull this step's per-task success rates into a batch-level aggregate.
    rates_file="${step_log_dir}/SUCCESS_RATES.txt"
    agg_file="${batch_dir}/SUCCESS_RATES__step${step}.txt"
    if [[ -f "${rates_file}" ]]; then
        cp "${rates_file}" "${agg_file}"
    fi
done

echo
echo "============================================================"
echo "  All ckpts done. See ${batch_summary}"
echo "  Per-step rates: ${batch_dir}/SUCCESS_RATES__step*.txt"
echo "============================================================"
exit "${overall_rc}"
