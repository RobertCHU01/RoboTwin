#!/bin/bash
# Evaluate a RISE DM05 checkpoint inside RoboTwin.
#
# Usage:
#   bash eval.sh <task_name> <task_config> <train_config_name> <checkpoint_dir> <seed> <gpu_id> [save_dir]
#
# If save_dir is provided, eval_policy.py writes _result.txt and videos there
# directly, instead of eval_result/<task>/<policy>/<task_config>/<ckpt>/<datetime>/.
#
# Example:
#   bash eval.sh adjust_bottle demo_clean \
#       Policy_dm05_dex_robotwin_adjust_bottle \
#       /path/to/checkpoints/Policy_dm05_dex_robotwin_adjust_bottle/exp/400 \
#       0 0

set -e

task_name=${1:?Usage: $0 task_name task_config train_config_name checkpoint_dir seed gpu_id [save_dir]}
task_config=${2:?}
train_config_name=${3:?}
checkpoint_dir=${4:?}
seed=${5:?}
gpu_id=${6:?}
save_dir=${7:-}

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mGPU: ${gpu_id}\033[0m"

# Add dm05 to PYTHONPATH.
# This file lives at <RISE_ROOT>/thirdparts/RoboTwin/policy/rise_dm05/eval.sh
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RISE_ROOT=$(cd "${SCRIPT_DIR}/../../../.." && pwd)
DM05_SRC="${RISE_ROOT}/policy_and_value/policy_offline_and_value/src"

export PYTHONPATH="${DM05_SRC}:${PYTHONPATH}"

# Move to the RoboTwin root (required by eval_policy.py for relative imports)
cd "${SCRIPT_DIR}/../.."

extra_overrides=()
if [[ -n "${save_dir}" ]]; then
    extra_overrides+=(--save_dir "${save_dir}")
fi

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py \
    --config policy/rise_dm05/deploy_policy.yml \
    --overrides \
    --task_name "${task_name}" \
    --task_config "${task_config}" \
    --train_config_name "${train_config_name}" \
    --checkpoint_dir "${checkpoint_dir}" \
    --ckpt_setting "$(basename "${checkpoint_dir}")" \
    --seed "${seed}" \
    --policy_name rise_dm05 \
    "${extra_overrides[@]}"
