# rise_pi05 — 在 RoboTwin 中评测 RISE openpi_value 策略

本目录是 RoboTwin 的一个 **policy 适配器**，把 RISE 的 `openpi_value`（pi0 系列）策略 checkpoint 接入 RoboTwin 仿真环境进行评测。它实现了 RoboTwin 评测框架要求的 `get_model / eval / reset_model` 三个接口，并提供从单任务、全任务到多 checkpoint 的批量评测脚本。

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `deploy_policy.py` | 适配器核心。把 RoboTwin 观测（head/left/right 相机 + 14 维 joint 状态）转成 `openpi_value` 策略输入，并执行推理。 |
| `deploy_policy.yml` | 评测配置模板，定义 `train_config_name`、`checkpoint_dir`、`pi0_step` 等参数（默认值均为 `null`，由命令行覆盖）。 |
| `eval.sh` | **单任务**评测脚本。 |
| `eval_all_tasks.sh` | **单 checkpoint、全部 50 个任务**的一键评测，按 GPU 数并行调度。 |
| `eval_all_ckpts.sh` | **多 checkpoint（多训练步）** 串行批量评测，逐个调用 `eval_all_tasks.sh`。 |
| `__init__.py` | 向 RoboTwin 导出 `get_model / eval / reset_model`。 |

## 前置条件

1. **`rise` conda 环境已激活**（包含 `openpi_value` 包），以及 **`robotwin` 仿真环境** 已按 `install_robotwin.sh` 安装好。注意二者是两套独立的 conda 环境，本评测脚本运行在 RoboTwin 环境一侧。
2. 已有一个训练好的 `openpi_value` 策略 checkpoint，例如：
   ```
   .../checkpoints/Policy_lerobot_robotwin_adjust_bottle/exp/30000
   ```
   `checkpoint_dir` 要指向 **具体的训练步目录**（即上面的 `30000`），而不是它的上级目录。
3. 对应的训练配置名 `train_config_name` 已经在 `openpi_value` 的 `training/config.py` 中注册，例如 `Policy_lerobot_robotwin_adjust_bottle`、`Policy_dex_robotwin_adjust_bottle`。

脚本会自动把 `policy_and_value/policy_offline_and_value/src` 加入 `PYTHONPATH`，无需手动设置。

## 观测约定

`deploy_policy.py` 中 `eval()` 使用的相机/状态映射如下（如需改用其它机型/相机命名，改这里）：

| 模型输入 | RoboTwin 观测来源 |
| --- | --- |
| `top_head`   | `observation["observation"]["head_camera"]["rgb"]` |
| `hand_right` | `observation["observation"]["right_camera"]["rgb"]` |
| `hand_left`  | `observation["observation"]["left_camera"]["rgb"]` |
| `state`      | `observation["joint_action"]["vector"]`（14 维） |

任务语言指令在每个 episode 开始时由 `TASK_ENV.get_instruction()` 自动获取。

## 用法

### 1. 单任务评测（`eval.sh`）

```bash
bash eval.sh <task_name> <task_config> <train_config_name> <checkpoint_dir> [dex_log] <seed> <gpu_id> [save_dir]
```

参数说明：

- `task_name`：RoboTwin 任务名，例如 `adjust_bottle`。
- `task_config`：RoboTwin 任务配置，例如 `demo_clean`。
- `train_config_name`：`openpi_value` 训练配置名。
- `checkpoint_dir`：checkpoint 训练步目录的**绝对路径**。
- `dex_log`：占位参数，默认 `0`；传 `1/true` 会额外导出 dexdata（3 视角 mp4 + jsonl + `episode_labels.json`）到 `<save_dir>/../dex/<task>/`。传 `""` 表示用默认值。
- `seed`：评测随机种子。
- `gpu_id`：使用的 GPU 编号（脚本内部会 `export CUDA_VISIBLE_DEVICES`）。
- `save_dir`（可选）：指定后，`_result.txt` 和视频直接写到这里；否则写到 RoboTwin 默认的 `eval_result/<task>/<policy>/<task_config>/<ckpt>/<datetime>/`。

示例：

```bash
bash eval.sh adjust_bottle demo_clean \
    Policy_lerobot_robotwin_adjust_bottle \
    /mlp_vepfs/share/xb/code/xiebin/projects_rl_v2/rise/policy_and_value/policy_offline_and_value/checkpoints/Policy_lerobot_robotwin_adjust_bottle/exp/30000 \
    1 0 0
```

> 注意 `pi0_step`（每次推理实际执行的动作步数）默认 50，定义在 `deploy_policy.yml`，必须 `<= 模型的 action_horizon（50）`。

### 2. 全部 50 个任务一键评测（`eval_all_tasks.sh`）

对同一个 checkpoint 跑全部 50 个 RoboTwin 任务，按 GPU 数量并行（每张卡同一时间跑一个任务，通过文件队列 + `flock` 调度）。

```bash
bash eval_all_tasks.sh <train_config_name> <checkpoint_dir> [dex_log] <gpus> [task_config] [seed] [log_dir]
```

- `gpus`：整数 `N`（使用 GPU `0..N-1`）或逗号分隔的编号列表，例如 `0,1,3,5`。
- `dex_log`：占位参数，默认 `0`，传 `""` 用默认值。
- 其余参数同上，均有默认值（`task_config=demo_clean`、`seed=0`）。

示例：

```bash
bash eval_all_tasks.sh \
    Policy_lerobot_robotwin_all \
    /path/to/checkpoints/Policy_lerobot_robotwin_all/exp/30000 \
    1 8 demo_clean 0
```

输出（默认在 `<repo>/eval_result/_rise_pi05_all/<timestamp>/`）：

- `SUMMARY.txt`：每个任务 OK/FAIL。
- `SUCCESS_RATES.txt`：每个任务的成功率汇总（缺失结果标 `MISSING`）。
- `<task>/run.log`、`<task>/_result.txt`、视频：每个任务的详细产物。

### 3. 多 checkpoint（多训练步）批量评测（`eval_all_ckpts.sh`）

对同一 `train_config_name` 下的多个训练步，**串行**逐个跑全部任务（每个步内部仍然用满所有 GPU）。

```bash
bash eval_all_ckpts.sh <train_config_name> <parent_ckpt_dir> <steps_csv> <gpus> [task_config] [seed] [dex_log] [batch_dir]
```

- `parent_ckpt_dir`：其直接子目录就是各个 `<step>/` 的父目录，例如 `.../checkpoints/<train_config>/<train_config>/`。脚本会拼成 `<parent_ckpt_dir>/<step>`。
- `steps_csv`：逗号分隔的训练步，例如 `10000,20000,30000`。
- `dex_log`：这里默认是 `1`（与前两个脚本默认 `0` 不同）。

示例：

```bash
bash eval_all_ckpts.sh Policy_lerobot_robotwin_clean_all \
    /.../checkpoints/Policy_lerobot_robotwin_clean_all/Policy_lerobot_robotwin_clean_all \
    10000,20000,30000 8
```

输出（默认在 `<repo>/eval_result/_rise_pi05_batch/<timestamp>/`）：

- `BATCH_SUMMARY.txt`：每个 step OK/FAIL。
- `SUCCESS_RATES__step<N>.txt`：每个 step 的成功率。
- `<train_config>__step<N>/`：每个 step 的完整 `eval_all_tasks` 产物。

## 直接调用 RoboTwin 的 eval_policy.py（进阶）

上面的脚本最终都会调用 RoboTwin 的 `script/eval_policy.py`，等价的底层命令为（需先 `cd` 到 RoboTwin 根目录）：

```bash
python script/eval_policy.py \
    --config policy/rise_pi05/deploy_policy.yml \
    --overrides \
    --task_name adjust_bottle \
    --task_config demo_clean \
    --train_config_name Policy_lerobot_robotwin_adjust_bottle \
    --checkpoint_dir /path/to/checkpoints/.../30000 \
    --ckpt_setting 30000 \
    --seed 0 \
    --policy_name rise_pi05
```

> `eval_policy.py` 对 override 的值用 `eval()` 解析，所以布尔值要写成首字母大写的 `True`/`False`（`eval.sh` 已帮你做了转换）。

## 常见问题

- **找不到 `openpi_value` 模块**：确认在 `rise` 环境中可 import；脚本已自动把 `policy_and_value/policy_offline_and_value/src` 加进 `PYTHONPATH`，若仍报错检查该路径是否存在。
- **`pi0_step` 报错**：必须 `<= 50`（模型 `action_horizon`），在 `deploy_policy.yml` 中调整。
- **想换相机/机型映射**：修改 `deploy_policy.py` 中 `eval()` 里的 `images` 字典键和观测来源。
- **Ctrl-C 没杀干净子进程**：`eval_all_tasks.sh` / `eval_all_ckpts.sh` 已用进程组 + `trap` 转发中断，正常情况下会清理 worker。
