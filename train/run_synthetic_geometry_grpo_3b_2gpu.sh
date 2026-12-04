#!/bin/bash
set -euo pipefail
cd /path/to/mmr1
module load gcc/11.2.0
module load cuda/12.8
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="${SYNTHETIC_GEOMETRY_GPUS:-0,1}"
export HF_HOME=/path/to/.cache/huggingface
export HF_HUB_CACHE="${HF_HOME}/transformers"
export HF_DATASETS_CACHE="${PWD}/runtime/synthetic_geometry/.arrow_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
# Create an isolated Ray instance restricted to GPUs 0 and 1.
export RAY_ADDRESS=local
ulimit -n 65536
MODEL_PATH=/path/to/.cache/huggingface/transformers/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3
CHECKPOINT_DIR="${PWD}/checkpoints/cvpr2026_reproduction/qwen2_5_vl_3b_grpo_synthetic_geometry_2gpu_bf16"
RESUME="${SYNTHETIC_GEOMETRY_RESUME:-false}"
RESUME_STAMP="$(date +%Y%m%dT%H%M%S)-$$"
if [[ "${RESUME}" == true ]]; then
    if [[ ! -f "${CHECKPOINT_DIR}/checkpoint_tracker.json" ]]; then
        echo "Cannot resume: no complete checkpoint tracker exists." >&2
        exit 1
    fi
    for name in experiment_config.json experiment_log.jsonl generations.log; do
        if [[ -f "${CHECKPOINT_DIR}/${name}" ]]; then
            cp "${CHECKPOINT_DIR}/${name}" "${CHECKPOINT_DIR}/${name}.before-resume-${SLURM_JOB_ID}-${RESUME_STAMP}"
        fi
    done
fi
python -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="${PWD}/runtime/synthetic_geometry/train.parquet" \
    data.val_files="${PWD}/runtime/synthetic_geometry/test.parquet" \
    data.rand_replacing=false \
    data.onlyreplaceimg=false \
    data.onlyreplacetext=false \
    data.filter_overlong_prompts_workers=1 \
    data.filter_overlong_prompts=false \
    data.dataloader_num_workers=0 \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.actor.optim.strategy=adamw_bf16 \
    worker.actor.optim.lr=1.0e-6 \
    worker.actor.optim.weight_decay=1.0e-2 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience="${SYNTHETIC_GEOMETRY_EXPERIENCE_MICRO_BATCH:-2}" \
    worker.actor.dynamic_batching="${SYNTHETIC_GEOMETRY_DYNAMIC_BATCHING:-true}" \
    worker.rollout.n=5 \
    worker.rollout.temperature=0.7 \
    worker.rollout.top_p=1.0 \
    worker.rollout.top_k=-1 \
    worker.rollout.tensor_parallel_size=2 \
    worker.rollout.limit_images=1 \
    worker.rollout.gpu_memory_utilization=0.45 \
    worker.rollout.enforce_eager=true \
    worker.reward.reward_function=./examples/reward_function/synthetic_geometry.py:compute_score \
    algorithm.kl_coef=0.01 \
    trainer.max_steps=60 \
    trainer.ray_num_cpus=8 \
    trainer.val_before_train=false \
    trainer.val_freq=10 \
    trainer.save_freq=1 \
    trainer.save_limit=2 \
    trainer.save_model_only=false \
    trainer.find_last_checkpoint="${RESUME}" \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.project_name=cvpr2026_reproduction \
    trainer.experiment_name=qwen2_5_vl_3b_grpo_synthetic_geometry_2gpu_bf16 \
    trainer.save_checkpoint_path="${CHECKPOINT_DIR}" \
    "trainer.logger=[file]"

ACTOR_DIR="${CHECKPOINT_DIR}/global_step_60/actor"
python scripts/model_merger.py --local_dir "${ACTOR_DIR}"
CUDA_VISIBLE_DEVICES=0 python scripts/eval_synthetic_geometry.py \
    --model "${ACTOR_DIR}/huggingface" \
    --output-dir "${PWD}/outputs/synthetic_geometry_3b/grpo_step60"
python scripts/regrade_synthetic_geometry.py "${PWD}/outputs/synthetic_geometry_3b/grpo_step60"
python scripts/regrade_synthetic_geometry.py "${PWD}/outputs/synthetic_geometry_3b/baseline"
python scripts/compare_synthetic_geometry_results.py
